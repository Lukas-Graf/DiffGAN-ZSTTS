"""
TBD
"""
import numpy as np
from utils.tools import pad_1D, pad_2D


class Collate_FN:
    """Universal Collate Function for PyTorch DataLoader (Streaming & Map-Style)."""

    def __init__(self, sort: bool = True, max_ref_len=None):
        """Parameters:

        sort (bool): Sort the batch by text length (descending)
        max_ref_len (int | None): Reference mels longer than this are randomly
            cropped to max_ref_len frames (MelEncoder positional table size).
            None disables cropping.
        """
        self.sort = sort
        self.max_ref_len = max_ref_len

    def __call__(self, batch: list[dict]):
        """Parameters:

        batch (list[dict]): A list of samples yielded by DataLoader
        (len = batch_size).

        Returns:
            tuple: A SINGLE padded batch tuple ready for model ingestion.
        """
        if self.sort:
            batch = sorted(
                batch, key=lambda x: x["text"].shape[0], reverse=True
            )

        ids = [sample["id"] for sample in batch]
        speakers = np.array([sample["speaker"] for sample in batch])
        texts = [sample["text"] for sample in batch]
        raw_texts = [sample["raw_text"] for sample in batch]
        mels = [sample["mel"] for sample in batch]
        pitches = [sample["pitch"] for sample in batch]
        energies = [sample["energy"] for sample in batch]
        durations = [sample["duration"] for sample in batch]

        ref_mels = [sample["ref_mel"] for sample in batch]

        # Frame-level phoneme targets of the reference for the CDFSE phoneme classifier
        ref_phonemes = [
            fit_length(np.repeat(s["ref_text"], s["ref_duration"].astype(int)), m.shape[0])
            for s, m in zip(batch, ref_mels)
        ]

        # Crop too long references (same window for mel and phoneme targets)
        if self.max_ref_len is not None:
            ref_mels, ref_phonemes = zip(*[
                random_crop(m, p, self.max_ref_len)
                for m, p in zip(ref_mels, ref_phonemes)
            ])

        text_lengths = np.array([text.shape[0] for text in texts])
        mel_lengths = np.array([mel.shape[0] for mel in mels])
        ref_mel_lengths = np.array([mel.shape[0] for mel in ref_mels])

        # Padding
        padded_texts = pad_1D(texts)
        padded_mels = pad_2D(mels)
        padded_pitches = pad_1D(pitches)
        padded_energies = pad_1D(energies)
        padded_durations = pad_1D(durations)
        padded_ref_mels = pad_2D(ref_mels)
        padded_ref_phonemes = pad_1D(ref_phonemes)

        return {
            "ids" : ids,
            "raw_texts" : raw_texts,
            "texts" : padded_texts,
            "texts_lengths" : text_lengths,
            "max_texts_length" : max(text_lengths),
            "ref_mels" : padded_ref_mels,
            "ref_mel_lens" : ref_mel_lengths,
            "ref_phonemes" : padded_ref_phonemes,
            "mels" : padded_mels,
            "mel_lengths" : mel_lengths,
            "max_mel_length" : max(mel_lengths),
            "p_targets" : padded_pitches,
            "e_targets" : padded_energies,
            "d_targets" : padded_durations,
            "speakers" : speakers,
        }


def fit_length(x, length):
    """ Cut or zero-pad x to length (MFA durations can differ by a frame from the mel) """
    return np.pad(x[:length], (0, max(0, length - len(x))))


def random_crop(mel, phonemes, max_len):
    """ Cut a random window of max_len frames out of mel and its frame-level phonemes """
    if mel.shape[0] <= max_len:
        return mel, phonemes
    start = np.random.randint(0, mel.shape[0] - max_len + 1)
    return mel[start:start + max_len], phonemes[start:start + max_len]
