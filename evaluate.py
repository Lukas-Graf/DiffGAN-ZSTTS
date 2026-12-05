"""
Objective zero-shot evaluation of generator checkpoints on LibriTTS dev-clean:
- WER / CER: Whisper transcript of the synthesized audio vs. the target text (intelligibility)
- SIM: cosine similarity of ECAPA speaker embeddings, synthesized audio vs. reference (speaker similarity)
The same metrics on the real target audio (row "GT") give the upper bound.

@author: Lukas Graf
"""
import os
# Colab has TensorFlow installed: hide its C++ info logs and keep transformers from importing it
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("USE_TF", "0")
import glob
import random
import argparse

import numpy as np
import pandas as pd
import torch
import yaml
import jiwer
import librosa
import soundfile as sf
from scipy.io import wavfile
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.tools import to_device
from utils.model import get_models, get_vocoder, synth_samples, generator_inputs
from modules.Dataset import DatasetVal

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EVAL_SR = 16000 # Whisper and ECAPA expect 16 kHz


def build_eval_list(corpus, out_path, n_per_speaker, min_dur, max_dur, seed):
    """
    Pairs per speaker: reference utterance A and a different target utterance B of the same speaker.
    Line format: ref_wav|target_text|target_wav (DatasetVal reads the first two fields)
    """
    rng = random.Random(seed)
    spk2utts = {}
    for wav in sorted(glob.glob(os.path.join(corpus, "*", "*", "*.wav"))):
        txt = wav.replace(".wav", ".normalized.txt")
        if not os.path.exists(txt) or not min_dur <= sf.info(wav).duration <= max_dur:
            continue
        with open(txt, "r", encoding="utf-8") as f:
            text = f.read().strip().replace("|", " ")
        spk = os.path.basename(wav).split("_")[0]
        spk2utts.setdefault(spk, []).append((wav, text))

    lines = []
    for spk, utts in sorted(spk2utts.items()):
        if len(utts) < 2:
            continue
        for tgt_wav, tgt_text in rng.sample(utts, min(n_per_speaker, len(utts))):
            ref_wav = rng.choice([u[0] for u in utts if u[0] != tgt_wav])
            lines.append(f"{ref_wav}|{tgt_text}|{tgt_wav}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Eval list: {len(lines)} pairs of {len(spk2utts)} speakers -> {out_path}")


def log_gpu(msg):
    if DEVICE.type == "cuda":
        print(f"[GPU] {msg}: allocated {torch.cuda.memory_allocated() / 2**30:.1f} GB, "
              f"reserved {torch.cuda.memory_reserved() / 2**30:.1f} GB, "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


def read_eval_list(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip("\n").split("|") for line in f if line.strip()]


def synthesize_all(generator, vocoder, loader, preprocess_config, seed):
    # Fixed seed -> every checkpoint gets the same diffusion noise
    torch.manual_seed(seed)
    wavs = []
    for batch in loader:
        batch = to_device(batch, DEVICE)
        with torch.no_grad():
            pred_gen = generator(**generator_inputs(batch))
            wavs += synth_samples(pred_gen, preprocess_config, vocoder)
    return wavs


def to_eval_sr(wav, sr):
    """int16 or float wav -> float32 at 16 kHz"""
    if np.issubdtype(wav.dtype, np.integer):
        wav = wav / 32768.0
    return librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=EVAL_SR)


class Scorer:
    def __init__(self, whisper_model, language):
        from transformers import pipeline
        from speechbrain.inference.speaker import EncoderClassifier

        self.asr = pipeline(
            "automatic-speech-recognition", model=whisper_model,
            dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32, device=DEVICE,
        )
        self.language = language
        self.ecapa = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="pretrained_models/spkrec-ecapa-voxceleb",
            run_opts={"device": str(DEVICE)},
        )

    def normalize(self, text):
        # Whisper's English normalizer: punctuation, casing, numbers, spelling
        return self.asr.tokenizer.normalize(text)

    def transcribe(self, wavs, batch_size=16):
        hyps = []
        for i in tqdm(range(0, len(wavs), batch_size), desc="  Whisper"):
            inputs = [{"raw": w, "sampling_rate": EVAL_SR} for w in wavs[i:i + batch_size]]
            out = self.asr(inputs, batch_size=batch_size,
                           generate_kwargs={"language": self.language, "task": "transcribe"})
            hyps += [o["text"].strip() for o in out]
        return hyps

    def embed(self, wav):
        # Failed syntheses can be only a few frames long, ECAPA needs a minimum length
        wav = np.pad(wav, (0, max(0, EVAL_SR // 2 - len(wav))))
        with torch.no_grad():
            emb = self.ecapa.encode_batch(torch.from_numpy(wav).unsqueeze(0).to(DEVICE))
        return emb.squeeze()

    def score(self, wavs, texts, ref_embs):
        hyps = self.transcribe(wavs)
        rows = []
        for wav, text, ref_emb, hyp in zip(tqdm(wavs, desc="  ECAPA"), texts, ref_embs, hyps):
            ref_norm, hyp_norm = self.normalize(text), self.normalize(hyp)
            sim = torch.nn.functional.cosine_similarity(self.embed(wav), ref_emb, dim=0)
            rows.append({
                "wer": jiwer.wer(ref_norm, hyp_norm) if ref_norm else np.nan,
                "cer": jiwer.cer(ref_norm, hyp_norm) if ref_norm else np.nan,
                "sim": sim.item(),
                "text": text,
                "transcript": hyp,
                # Corpus-level WER/CER over all words instead of the mean over utterances
                "_ref_norm": ref_norm,
                "_hyp_norm": hyp_norm,
            })
        return pd.DataFrame(rows)


def summarize(name, df):
    refs, hyps = df["_ref_norm"].tolist(), df["_hyp_norm"].tolist()
    return {"step": name, "wer": jiwer.wer(refs, hyps), "cer": jiwer.cer(refs, hyps),
            "sim": df["sim"].mean(), "n": len(df)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore_steps", type=int, nargs="+", required=True,
                        help="checkpoints to evaluate, e.g. 160000 200000 240000")
    parser.add_argument("--corpus", type=str, default=None,
                        help="raw LibriTTS dev-clean dir (<spk>/<chapter>/*.wav + *.normalized.txt)")
    parser.add_argument("--eval_list", type=str, default=None,
                        help="pair list ref_wav|text|target_wav, built from --corpus if it does not exist "
                             "(default: <result_path>/eval/eval_list.txt)")
    parser.add_argument("--n_per_speaker", type=int, default=5)
    parser.add_argument("--min_dur", type=float, default=2.0)
    parser.add_argument("--max_dur", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--whisper_model", type=str, default="openai/whisper-large-v3")
    parser.add_argument("--language", type=str, default="en")
    parser.add_argument("--save_wavs", action="store_true", help="save synthesized wavs per step")
    parser.add_argument("--out_dir", type=str, default=None, help="default: <result_path>/eval")
    parser.add_argument("-p", "--preprocess_config", type=str, required=True, help="path to preprocess.yaml")
    parser.add_argument("-m", "--model_config", type=str, required=True, help="path to model.yaml")
    parser.add_argument("-t", "--train_config", type=str, required=True, help="path to train.yaml")
    args = parser.parse_args()

    preprocess_config = yaml.load(open(args.preprocess_config, "r"), Loader=yaml.FullLoader)
    model_config = yaml.load(open(args.model_config, "r"), Loader=yaml.FullLoader)
    train_config = yaml.load(open(args.train_config, "r"), Loader=yaml.FullLoader)
    sample_rate = preprocess_config["preprocessing"]["audio"]["sampling_rate"]

    out_dir = args.out_dir or os.path.join(train_config["path"]["result_path"], "eval")
    os.makedirs(out_dir, exist_ok=True)
    eval_list = args.eval_list or os.path.join(out_dir, "eval_list.txt")
    if not os.path.exists(eval_list):
        if args.corpus is None:
            raise ValueError(f"{eval_list} does not exist, pass --corpus to build it")
        build_eval_list(args.corpus, eval_list, args.n_per_speaker, args.min_dur, args.max_dur, args.seed)
    pairs = read_eval_list(eval_list)
    texts = [p[1] for p in pairs]

    # 1. Synthesize every checkpoint first, the scoring models are loaded afterwards
    dataset = DatasetVal(eval_list, preprocess_config, max_ref_len=model_config["max_seq_len"])
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=dataset.collate_fn)
    vocoder = get_vocoder(model_config)
    synth = {}
    for step in args.restore_steps:
        print(f"\n=== Synthesizing step {step} ({len(pairs)} utterances) ===")
        generator, _discriminator = get_models(
            preprocess_config, model_config, train_config, DEVICE, step, train=False
        )
        synth[step] = synthesize_all(generator, vocoder, loader, preprocess_config, args.seed)
        if args.save_wavs:
            os.makedirs(os.path.join(out_dir, str(step)), exist_ok=True)
            for (_ref, _text, tgt), wav in zip(pairs, synth[step]):
                wavfile.write(os.path.join(out_dir, str(step), os.path.basename(tgt)), sample_rate, wav)
        log_gpu(f"after synthesis of step {step}")
        del generator, _discriminator
        torch.cuda.empty_cache()
    del vocoder
    torch.cuda.empty_cache()
    log_gpu("after freeing generator and vocoder")

    # 2. Score: ground truth (upper bound) and every checkpoint against the same references
    print("\n=== Loading Whisper and ECAPA ===")
    scorer = Scorer(args.whisper_model, args.language)
    log_gpu("after loading the scoring models")
    ref_wavs = [to_eval_sr(*librosa.load(p[0], sr=None)) for p in pairs]
    gt_wavs = [to_eval_sr(*librosa.load(p[2], sr=None)) for p in pairs]
    # Reference embeddings are the same for every row (GT and all checkpoints) -> compute once
    ref_embs = [scorer.embed(w) for w in tqdm(ref_wavs, desc="  ECAPA references")]

    summary = []
    print("\n=== Scoring GT ===")
    results = {"GT": scorer.score(gt_wavs, texts, ref_embs)}
    for step in args.restore_steps:
        print(f"\n=== Scoring step {step} ===")
        wavs = [to_eval_sr(w, sample_rate) for w in synth[step]]
        results[step] = scorer.score(wavs, texts, ref_embs)
        log_gpu(f"after scoring step {step}")

    for name, df in results.items():
        df.insert(0, "ref_wav", [p[0] for p in pairs])
        df.insert(1, "target_wav", [p[2] for p in pairs])
        summary.append(summarize(name, df))
        df.drop(columns=["_ref_norm", "_hyp_norm"]).to_csv(
            os.path.join(out_dir, f"metrics_{name}.csv"), index=False
        )

    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    print(summary.to_string(index=False, formatters={
        "wer": "{:.2%}".format, "cer": "{:.2%}".format, "sim": "{:.3f}".format,
    }))
    # python evaluate.py --restore_steps 160000 200000 240000 --corpus data/LibriTTS/dev-clean -p config/libri-360/preprocess.yaml -m config/libri-360/model.yaml -t config/libri-360/train.yaml
