"""
Prints the data distribution per source of a multilingual train.yaml (dataset.sources):
utterances, speakers, hours, hours per speaker, mel lengths and the (normalized) pitch / energy
values. Pitch and energy are read from a random sample only (they are frame-level arrays).

Run via -> python data/check_distribution.py -t config/libri-cml-joint/train.yaml [-n 2000]
@author: Lukas Graf
"""
import os
import argparse

import yaml
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from dotenv import load_dotenv
from datasets import load_dataset


def describe(source: dict, split: str, n_sample: int, hop_length: int, sampling_rate: int) -> dict:
    ds = load_dataset(source["name"], split=split).with_format("numpy")
    speakers = ds.data.column("speaker").to_numpy()
    # mel length = sum of the phoneme durations (frames), summed in arrow without decoding rows
    durations = pa.chunked_array(ds.data.column("duration").chunks).combine_chunks()
    mel_lens = np.bincount(
        pc.list_parent_indices(durations).to_numpy(),
        weights=pc.list_flatten(durations).to_numpy(), minlength=len(ds)
    )
    hours = mel_lens.sum() * hop_length / sampling_rate / 3600

    rng = np.random.default_rng(0)
    sample = ds.select_columns(["pitch", "energy"]).select(
        rng.choice(len(ds), size=min(n_sample, len(ds)), replace=False)
    )
    pitch = np.concatenate(list(sample["pitch"]))
    energy = np.concatenate(list(sample["energy"]))

    n_speakers = len(np.unique(speakers))
    return {
        "utterances": len(ds),
        "speakers": n_speakers,
        "hours": hours,
        "hours/speaker": hours / n_speakers,
        "mel len (mean/p95/max)": (mel_lens.mean(), np.percentile(mel_lens, 95), mel_lens.max()),
        "pitch (mean/std/min/max)": (pitch.mean(), pitch.std(), pitch.min(), pitch.max()),
        "energy (mean/std/min/max)": (energy.mean(), energy.std(), energy.min(), energy.max()),
    }


def fmt(value) -> str:
    if isinstance(value, tuple):
        return " / ".join(f"{v:.2f}" for v in value)
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


if __name__ == "__main__":
    from huggingface_hub import login
    load_dotenv()
    if os.getenv("HF_TOKEN"):
        login(token=os.getenv("HF_TOKEN"))

    parser = argparse.ArgumentParser()
    parser.add_argument("-t", "--train_config", type=str, required=True, help="path to train.yaml")
    parser.add_argument("-p", "--preprocess_config", type=str, default=None,
                        help="preprocess.yaml for hop length / sampling rate (default 256 / 22050)")
    parser.add_argument("-n", "--n_sample", type=int, default=2000,
                        help="utterances per source for the pitch / energy values")
    parser.add_argument("-s", "--split", type=str, default="train")
    args = parser.parse_args()

    with open(args.train_config, encoding="utf-8") as f:
        sources = yaml.load(f, Loader=yaml.FullLoader)["dataset"]["sources"]
    hop_length, sampling_rate = 256, 22050
    if args.preprocess_config:
        with open(args.preprocess_config, encoding="utf-8") as f:
            audio = yaml.load(f, Loader=yaml.FullLoader)["preprocessing"]
        hop_length = audio["stft"]["hop_length"]
        sampling_rate = audio["audio"]["sampling_rate"]

    results = {
        f"{s['language']} ({s['name']})": describe(s, args.split, args.n_sample, hop_length, sampling_rate)
        for s in sources
    }
    total_hours = sum(r["hours"] for r in results.values())
    for name, result in results.items():
        print(f"\n{name}")
        for key, value in result.items():
            print(f"  {key:<28} {fmt(value)}")
        print(f"  {'share of hours':<28} {100 * result['hours'] / total_hours:.1f} %")

    # Pitch / energy are normalized per dataset -> their mean/std should be about 0 / 1 everywhere
    for key in ("pitch (mean/std/min/max)", "energy (mean/std/min/max)"):
        means = [r[key][0] for r in results.values()]
        stds = [r[key][1] for r in results.values()]
        if max(means) - min(means) > 0.2 or max(stds) / min(stds) > 1.2:
            print(f"\nWarning: {key.split()[0]} distributions differ between the sources")
