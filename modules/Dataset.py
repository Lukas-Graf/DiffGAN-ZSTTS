"""
Classes for processing data and creating the dataset for
model training. Rewroten to support loading from huggingface

File written in pylint standard
@author: Lukas Graf
"""
import os
import re
import json
import random
import subprocess
import tempfile
import unicodedata
from collections import defaultdict
from string import punctuation

import librosa
import nltk
import numpy as np
from g2p_en import G2p
from datasets import load_dataset, concatenate_datasets
from torch.utils.data import  Dataset

from utils.tools import pad_1D, pad_2D
from preprocessing.text import text_to_sequence
from preprocessing.text.cleaners import german_cleaners
import preprocessing.audio as Audio
from preprocessing.audio.stft import TacotronSTFT


def speaker_offsets(sources: list[dict]) -> list[int]:
    """ Speaker ID offset of every source: the number of speakers in the sources before it.
    Every source's "speaker" column starts at 0, so the IDs of a merged dataset would overlap. """
    offsets, total = [], 0
    for source in sources:
        offsets.append(total)
        if "meta" in source:
            with open(os.path.join(source["meta"], "speakers.json"), encoding="utf-8") as f:
                total += len(json.load(f))
    return offsets


class DatasetFull(Dataset):
    def __init__(self, sources: str | list[dict], preprocess_config: dict,
                 split: str, sort=False, drop_last=False) -> None:
        """
        Parameters:
            sources: HF dataset name, or a list of {name, meta, language} dicts (train.yaml) that
                are merged at load time. The speaker IDs of every source are shifted by the
                number of speakers of the sources before it (see speaker_offsets).
        """
        super().__init__()

        if isinstance(sources, str):
            sources = [{"name": sources}]
        self.sources = sources
        self.cleaners = preprocess_config["preprocessing"]["text"]["text_cleaners"]
        self.split = split
        self.sort = sort
        self.drop_last = drop_last

        # Load and merge datasets (concatenate_datasets only joins the arrow tables, no copy)
        parts = [
            load_dataset(path=source["name"], split=self.split, streaming=False)
            for source in sources
        ]
        self.ds = concatenate_datasets(parts).with_format("numpy")

        # Rows of every source in the merged dataset: (language, start, end)
        default_language = preprocess_config["preprocessing"]["text"]["language"]
        bounds = np.cumsum([0] + [len(part) for part in parts])
        self.source_ranges = [
            (source.get("language", default_language), int(start), int(end))
            for source, start, end in zip(sources, bounds[:-1], bounds[1:])
        ]

        # Speaker IDs without overlap between the sources
        row_offsets = np.repeat(speaker_offsets(sources), [len(part) for part in parts])
        self.speakers = self.ds.data.column("speaker").to_numpy() + row_offsets

        # Speaker -> sample indices, used to pick a reference utterance of the same speaker
        self.spk2idx = defaultdict(list)
        for i, spk in enumerate(self.speakers):
            self.spk2idx[int(spk)].append(i)

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, index):
        sample = self.ds[index]
        sample["speaker"] = self.speakers[index]
        sample["text"] = np.array(
            text_to_sequence(sample["text"], self.cleaners)
        )

        # Reference: other utterance (different text) of the same speaker,
        # forces the speaker encoder to disentangle speaker and content!!
        others = [i for i in self.spk2idx[int(self.speakers[index])] if i != index] or [index]
        ref = self.ds[random.choice(others)]
        sample["ref_mel"] = ref["mel"]
        sample["ref_text"] = np.array(text_to_sequence(ref["text"], self.cleaners))
        sample["ref_duration"] = ref["duration"]

        return sample

    def inference_pair(self, start: int, end: int, seed: int,
                       min_frames: int, max_frames: int) -> tuple[int, int]:
        """
        Fixed (target, reference) rows in [start, end) for the inference clips of the validation:
        the first target (seeded order) of min_frames..max_frames frames with another utterance of
        the same speaker of at least min_frames frames as reference. Same seed -> same pair.
        """
        rng = random.Random(seed)
        candidates = list(range(start, end))
        rng.shuffle(candidates)
        def n_frames(i):
            return int(np.sum(self.ds[i]["duration"]))

        for target in candidates[:500]:
            if not min_frames <= n_frames(target) <= max_frames:
                continue
            refs = [i for i in self.spk2idx[int(self.speakers[target])] if i != target]
            rng.shuffle(refs)
            for ref in refs[:20]:
                if n_frames(ref) >= min_frames:
                    return target, ref
        raise ValueError(f"No inference pair of {min_frames}-{max_frames} frames in rows {start}-{end}")


class DatasetVal(Dataset):
    """
    Inference data from a text file, one utterance per line: ref_wav_path|text[|language].
    The language (en, de) is optional and defaults to the config's language; a "multi"
    config needs it on every line.
    """
    def __init__(self, filepath, preprocess_config, max_ref_len=None):
        self.cleaners = preprocess_config["preprocessing"]["text"]["text_cleaners"]
        self.language = preprocess_config["preprocessing"]["text"]["language"]
        self.STFT = TacotronSTFT(
            preprocess_config["preprocessing"]["stft"]["filter_length"],
            preprocess_config["preprocessing"]["stft"]["hop_length"],
            preprocess_config["preprocessing"]["stft"]["win_length"],
            preprocess_config["preprocessing"]["mel"]["n_mel_channels"],
            preprocess_config["preprocessing"]["audio"]["sampling_rate"],
            preprocess_config["preprocessing"]["mel"]["mel_fmin"],
            preprocess_config["preprocessing"]["mel"]["mel_fmax"],
        )
        # g2p_en only downloads averaged_perceptron_tagger, nltk >= 3.9 needs the _eng variant
        try:
            nltk.data.find("taggers/averaged_perceptron_tagger_eng")
        except LookupError:
            nltk.download("averaged_perceptron_tagger_eng", quiet=True)
        self.g2p = G2p()
        self.preprocess_config = preprocess_config
        self.inference_config = preprocess_config.get("inference", {})
        self.lexicons = {}
        self.max_ref_len = max_ref_len # model max_seq_len, training crops references to it

        self.basename, self.text, self.raw_text, self.ref_mel = self.process_meta(
            filepath
        )

    def __len__(self):
        return len(self.text)

    def __getitem__(self, idx):
        basename = self.basename[idx]
        raw_text = self.raw_text[idx]
        phone = self.text[idx]
        ref_mel = self.ref_mel[idx]

        return (basename, phone, raw_text, ref_mel)

    def process_meta(self, filename):
        with open(filename, "r", encoding="utf-8") as f:
            names = []
            phones = []
            raw_texts = []
            mels = []
            for line in f.readlines():
                # audio_path|text[|language], further fields (e.g. target wav in evaluate.py) are ignored
                fields = line.strip("\n").split("|")
                n, r = fields[:2]
                language = fields[2].strip() if len(fields) > 2 and fields[2].strip() in ("en", "de") else self.language
                if language not in ("en", "de"):
                    raise ValueError(
                        f"No language (en, de) for '{n}': add it as 3rd field, e.g. wav|text|de"
                    )
                names.append(n)
                raw_texts.append(r)

                if language == "de":
                    phone = self.preprocess_german(r)
                else:
                    phone = self.preprocess_english(r, self.preprocess_config)
                phones.append(phone)

                wav, _ = librosa.load(n, sr=self.preprocess_config["preprocessing"]["audio"]["sampling_rate"])
                # Same peak normalization as prepare_align.py, the model only saw references at peak 1.0
                if np.abs(wav).max() > 0:
                    wav = wav / np.abs(wav).max()
                mel, _energy = Audio.tools.get_mel_from_wav(wav, self.STFT)
                # Deterministic crop (training: random window in Collate_FN)
                mels.append(mel.T[:self.max_ref_len])
            return names, phones, raw_texts, mels

    @staticmethod
    def find_lexicon(path_config):
        # lexicon_path is local, lexicon_fallback is the copy on Google Drive (Colab)
        candidates = [path_config["lexicon_path"], path_config.get("lexicon_fallback")]
        for path in candidates:
            if path and os.path.exists(path):
                return path
        raise FileNotFoundError(f"Lexicon not found, tried: {[c for c in candidates if c]}")

    def read_lexicon(self, lex_path):
        """ word -> phones. MFA dictionaries have 4 probability columns before the phones. """
        lexicon = {}
        with open(os.path.expanduser(lex_path), encoding="utf-8") as f:
            for line in f:
                temp = line.split()
                if not temp:
                    continue
                word = temp[0]
                phones = temp[1:]
                while phones and re.fullmatch(r"\d+(\.\d+)?", phones[0]):
                    phones = phones[1:]
                if word.lower() not in lexicon:
                    lexicon[word.lower()] = phones
        return lexicon

    def get_lexicon(self, language):
        """ Lexicon of the language, read once. English falls back to path.lexicon_path. """
        if language not in self.lexicons:
            paths = self.inference_config.get("lexicon", {})
            if language not in paths and language == "en":
                paths = {"en": self.find_lexicon(self.preprocess_config["path"])}
            self.lexicons[language] = self.read_lexicon(paths[language])
        return self.lexicons[language]

    def phones_to_sequence(self, phones):
        phones = "{" + "}{".join(phones) + "}"
        phones = re.sub(r"\{[^\w\s]?\}", "{sp}", phones)
        phones = phones.replace("}{", " ")

        return np.array(text_to_sequence(phones, self.cleaners))

    def preprocess_english(self, text, preprocess_config):
        text = text.rstrip(punctuation)
        lexicon = self.get_lexicon("en")

        phones = []
        words = re.split(r"([,;.\-\?\!\s+])", text)
        for w in words:
            if w.lower() in lexicon:
                phones += lexicon[w.lower()]
            else:
                phones += list(filter(lambda p: p != " ", self.g2p(w)))

        return self.phones_to_sequence(phones)

    def preprocess_german(self, text):
        """ Same text frontend as in training: german_cleaners, german_mfa dictionary and
        the MFA G2P model for words that are not in the dictionary. """
        text = german_cleaners(text.rstrip(punctuation))
        lexicon = self.get_lexicon("de")

        words = [w for w in re.split(r"([,;.\-\?\!\s+])", text) if w.strip()]
        oov = sorted({w for w in words if re.search(r"\w", w) and w not in lexicon})
        lexicon.update(self.mfa_g2p(oov))

        phones = []
        for w in words:
            if w in lexicon:
                phones += lexicon[w]
            elif re.search(r"\w", w):
                phones.append("spn") # G2P failed
            else:
                phones.append(w) # punctuation -> sp
        return self.phones_to_sequence(phones)

    def mfa_g2p(self, words):
        """ Pronunciations from the MFA G2P model (conda env of the alignment, needs pynini) """
        if not words:
            return {}
        # MFA drops letters outside its alphabet (ę, é, ...) from the returned word -> strip
        # their diacritics before (umlauts and ß stay) and map the result back to the word
        g2p_words = {
            w: "".join(
                c for c in "".join(
                    c if c in "äöüß" else unicodedata.normalize("NFKD", c) for c in w
                ) if not unicodedata.combining(c)
            )
            for w in words
        }
        conda = os.path.expanduser(self.inference_config.get("conda", "conda"))
        conda_env = self.inference_config.get("conda_env", "aligner")
        g2p_model = self.inference_config.get("g2p_model", {}).get("de", "german_mfa")
        with tempfile.TemporaryDirectory() as tmp:
            in_path = os.path.join(tmp, "words.txt")
            out_path = os.path.join(tmp, "pronunciations.txt")
            with open(in_path, "w", encoding="utf-8") as f:
                f.write("\n".join(sorted(set(g2p_words.values()))) + "\n")
            try:
                subprocess.run(
                    [conda, "run", "-n", conda_env, "mfa", "g2p", in_path, g2p_model, out_path],
                    check=True, capture_output=True, text=True,
                )
                pronunciations = self.read_lexicon(out_path)
                return {w: pronunciations[g] for w, g in g2p_words.items() if g in pronunciations}
            except (OSError, subprocess.CalledProcessError) as e:
                print(f"Warning: MFA G2P failed ({e}), 'spn' for: {', '.join(words)}")
                return {}

    def collate_fn(self, data):
        ids = [d[0] for d in data]
        texts = [d[1] for d in data]
        raw_texts = [d[2] for d in data]
        text_lengths = np.array([text.shape[0] for text in texts])

        mels = [d[3] for d in data]
        mel_lengths = np.array([mel.shape[0] for mel in mels])

        padded_texts = pad_1D(texts)
        padded_mels = pad_2D(mels)

        # Zero-shot inference: the wav is only the reference, the mel is generated
        return {
            "ids" : ids,
            "raw_texts" : raw_texts,
            "texts" : padded_texts,
            "texts_lengths" : text_lengths,
            "max_texts_length" : max(text_lengths),
            "ref_mels" : padded_mels,
            "ref_mel_lens" : mel_lengths,
            "mels" : None,
            "mel_lengths" : None,
            "max_mel_length" : None,
            "p_targets" : None,
            "e_targets" : None,
            "d_targets" : None,
            "speakers" : None,
        }


if __name__ == "__main__":
    pass
