"""
Finds the pipeline stage that makes a checkpoint unintelligible. The same utterances are synthesized with:
- predicted: predicted durations, pitch and energy (normal inference)
- real_dur:  real durations, predicted pitch and energy
- real_all:  real durations, pitch and energy
- vocoder:   the real mel through HiFi-GAN (no generator, upper bound of this pipeline)

Runs on preprocessed datasets, which have MFA phonemes and real variance targets:
"val" has unseen speakers, "train" has seen speakers.
Scores are WER / CER (Whisper), SIM (ECAPA) and the share of correct words per position in the sentence.

@author: Lukas Graf
"""
import os
import random
import argparse

import numpy as np
import pandas as pd
import torch
import yaml
import jiwer
from scipy.io import wavfile
from torch.utils.data import DataLoader, Subset

# evaluate has to be imported first, it sets the environment for TensorFlow and transformers
from evaluate import Scorer, to_eval_sr, summarize, log_gpu, EVAL_SR
from modules.CollateFN import Collate_FN
from modules.Dataset import DatasetFull
from utils.model import get_models, get_vocoder, synth_samples, generator_inputs
from utils.tools import to_device

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Real values passed to the generator per condition, everything else is predicted
LENGTHS = ("mel_lengths", "max_mel_length", "d_targets")
CONDITIONS = {
    "predicted": (),
    "real_dur": LENGTHS,
    "real_all": LENGTHS + ("p_targets", "e_targets"),
}
N_POSITIONS = 5


def pick_indices(dataset, n, min_dur, max_dur, seed, frames_per_second):
    """ n random utterances of min_dur to max_dur seconds """
    picked = []
    for i in np.random.default_rng(seed).permutation(len(dataset)).tolist():
        if min_dur <= dataset.ds[i]["duration"].sum() / frames_per_second <= max_dur:
            picked.append(i)
            if len(picked) == n:
                break
    return picked


def load_batches(dataset_name, args, preprocess_config, max_ref_len, frames_per_second):
    """ Fixed list of batches -> every condition gets the same utterances and reference crops """
    dataset = DatasetFull(dataset_name, preprocess_config, split="train")
    indices = pick_indices(dataset, args.n, args.min_dur, args.max_dur, args.seed, frames_per_second)
    loader = DataLoader(
        Subset(dataset, indices), batch_size=args.batch_size, shuffle=False,
        collate_fn=Collate_FN(sort=False, max_ref_len=max_ref_len),
    )
    return list(loader)


def condition_inputs(batch, real_keys):
    inputs = generator_inputs(batch)
    inputs["mels"] = None # None -> sampling like in inference
    for key in CONDITIONS["real_all"]:
        if key not in real_keys:
            inputs[key] = None
    return inputs


def synthesize_condition(generator, vocoder, batches, real_keys, preprocess_config, seed):
    # Fixed seed -> every condition gets the same diffusion noise
    torch.manual_seed(seed)
    wavs = []
    for batch in batches:
        batch = to_device(batch, DEVICE)
        with torch.no_grad():
            pred_gen = generator(**condition_inputs(batch, real_keys))
        wavs += synth_samples(pred_gen, preprocess_config, vocoder)
    return wavs


def vocode_batches(vocoder, batches, mel_key, length_key, preprocess_config):
    """ Real mels -> wavs, same format as the generator output """
    wavs = []
    for batch in batches:
        batch = to_device(batch, DEVICE)
        pred = {"predicted_x0": batch[mel_key], "mel_lengths": batch[length_key]}
        wavs += synth_samples(pred, preprocess_config, vocoder)
    return wavs


def correct_by_position(refs, hyps):
    """ Share of correct reference words per part of the sentence """
    correct, total = np.zeros(N_POSITIONS), np.zeros(N_POSITIONS)
    for ref, hyp in zip(refs, hyps):
        n_words = len(ref.split())
        if not n_words:
            continue
        hit = np.zeros(n_words)
        if hyp.split():
            for chunk in jiwer.process_words(ref, hyp).alignments[0]:
                if chunk.type == "equal":
                    hit[chunk.ref_start_idx:chunk.ref_end_idx] = 1
        positions = np.arange(n_words) * N_POSITIONS // n_words
        np.add.at(correct, positions, hit)
        np.add.at(total, positions, 1)
    return correct / np.maximum(total, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore_step", type=int, required=True, help="checkpoint to diagnose")
    parser.add_argument("--datasets", type=str, nargs="+", default=["val", "train"], choices=["val", "train"],
                        help="val: unseen speakers, train: seen speakers")
    parser.add_argument("--n", type=int, default=100, help="utterances per dataset")
    parser.add_argument("--min_dur", type=float, default=2.0)
    parser.add_argument("--max_dur", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--whisper_model", type=str, default="openai/whisper-large-v3")
    parser.add_argument("--language", type=str, default="en")
    parser.add_argument("--save_wavs", action="store_true", help="save the wavs per dataset and condition")
    parser.add_argument("--out_dir", type=str, default=None, help="default: <result_path>/diagnose_<step>")
    parser.add_argument("-p", "--preprocess_config", type=str, required=True, help="path to preprocess.yaml")
    parser.add_argument("-m", "--model_config", type=str, required=True, help="path to model.yaml")
    parser.add_argument("-t", "--train_config", type=str, required=True, help="path to train.yaml")
    args = parser.parse_args()

    preprocess_config = yaml.load(open(args.preprocess_config, "r"), Loader=yaml.FullLoader)
    model_config = yaml.load(open(args.model_config, "r"), Loader=yaml.FullLoader)
    train_config = yaml.load(open(args.train_config, "r"), Loader=yaml.FullLoader)
    sample_rate = preprocess_config["preprocessing"]["audio"]["sampling_rate"]
    frames_per_second = sample_rate / preprocess_config["preprocessing"]["stft"]["hop_length"]
    names = {"val": train_config["dataset"]["val_name"], "train": train_config["dataset"]["name"]}

    out_dir = args.out_dir or os.path.join(train_config["path"]["result_path"], f"diagnose_{args.restore_step}")
    os.makedirs(out_dir, exist_ok=True)

    # Reference crops in Collate_FN and reference choice in DatasetFull
    random.seed(args.seed)
    np.random.seed(args.seed)

    # 1. Synthesize everything first, the scoring models are loaded afterwards
    generator, _discriminator = get_models(
        preprocess_config, model_config, train_config, DEVICE, args.restore_step, train=False
    )
    vocoder = get_vocoder(model_config)
    data = {}
    for name in args.datasets:
        print(f"\n=== Loading {names[name]} ===")
        batches = load_batches(names[name], args, preprocess_config, model_config["max_seq_len"], frames_per_second)
        wavs = {}
        for condition, real_keys in CONDITIONS.items():
            print(f"=== Synthesizing {name} / {condition} ===")
            wavs[condition] = synthesize_condition(generator, vocoder, batches, real_keys, preprocess_config, args.seed)
        wavs["vocoder"] = vocode_batches(vocoder, batches, "mels", "mel_lengths", preprocess_config)
        data[name] = {
            "wavs": wavs,
            "ids": [str(i) for b in batches for i in b["ids"]],
            "texts": [str(t) for b in batches for t in b["raw_texts"]],
            # The raw reference wav is not available here -> reference through the vocoder for all conditions
            "refs": vocode_batches(vocoder, batches, "ref_mels", "ref_mel_lens", preprocess_config),
        }
        log_gpu(f"after synthesis of {name}")
    del generator, _discriminator, vocoder
    torch.cuda.empty_cache()

    # 2. Score
    print("\n=== Loading Whisper and ECAPA ===")
    scorer = Scorer(args.whisper_model, args.language)
    summary = []
    for name, entry in data.items():
        ref_embs = [scorer.embed(to_eval_sr(w, sample_rate)) for w in entry["refs"]]
        for condition, wavs in entry["wavs"].items():
            print(f"\n=== Scoring {name} / {condition} ===")
            df = scorer.score([to_eval_sr(w, sample_rate) for w in wavs], entry["texts"], ref_embs)
            df.insert(0, "id", entry["ids"])

            row = {"dataset": name, "condition": condition, **summarize(condition, df)}
            del row["step"]
            row["median_wer"] = df["wer"].median()
            row["capped_wer"] = df["wer"].clip(upper=1.0).mean() # Whisper loops cannot dominate
            positions = correct_by_position(df["_ref_norm"], df["_hyp_norm"])
            row.update({f"correct_pos{i + 1}": p for i, p in enumerate(positions)})
            summary.append(row)

            df.drop(columns=["_ref_norm", "_hyp_norm"]).to_csv(
                os.path.join(out_dir, f"metrics_{name}_{condition}.csv"), index=False
            )
            if args.save_wavs:
                wav_dir = os.path.join(out_dir, "wavs", name, condition)
                os.makedirs(wav_dir, exist_ok=True)
                for utt_id, wav in zip(entry["ids"], wavs):
                    wavfile.write(os.path.join(wav_dir, f"{utt_id}.wav"), sample_rate, wav)

    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    print("\n" + summary.round(3).to_string(index=False))
    print(f"\nResults in {out_dir}")
    # python diagnose.py --restore_step 180000 --save_wavs -p config/libri-360/preprocess.yaml -m config/libri-360/model.yaml -t config/libri-360/train.yaml
