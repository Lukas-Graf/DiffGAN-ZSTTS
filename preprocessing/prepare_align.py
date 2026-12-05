"""
TBD
"""

import io
import os
import argparse
from concurrent.futures import (
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed, wait,
    FIRST_COMPLETED
)

import yaml
import librosa
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from tqdm import tqdm
from scipy.io import wavfile
from dotenv import load_dotenv
from datasets import load_dataset, Audio
from huggingface_hub import HfFileSystem

from text import _clean_text


def prepare_align(config):
    in_dir = config["path"]["corpus_path"]
    out_dir = config["path"]["raw_path"]
    sampling_rate = config["preprocessing"]["audio"]["sampling_rate"]
    max_wav_value = config["preprocessing"]["audio"]["max_wav_value"]
    cleaners = config["preprocessing"]["text"]["text_cleaners"]
    for speaker in tqdm(os.listdir(in_dir)):
        for chapter in os.listdir(os.path.join(in_dir, speaker)):
            for file_name in os.listdir(os.path.join(in_dir, speaker, chapter)):
                if file_name[-4:] != ".wav":
                    continue
                base_name = file_name[:-4]
                text_path = os.path.join(
                    in_dir, speaker, chapter, f"{base_name}.normalized.txt"
                )
                wav_path = os.path.join(
                    in_dir, speaker, chapter, f"{base_name}.wav"
                )
                with open(text_path) as f:
                    text = f.readline().strip("\n")
                text = _clean_text(text, cleaners)

                os.makedirs(os.path.join(out_dir, speaker), exist_ok=True)
                wav, _ = librosa.load(wav_path, sr=sampling_rate)
                wav = wav / max(abs(wav)) * max_wav_value
                wavfile.write(
                    os.path.join(out_dir, speaker, f"{base_name}.wav"),
                    sampling_rate,
                    wav.astype(np.int16),
                )
                with open(
                    os.path.join(out_dir, speaker, f"{base_name}.lab"),
                    "w",
                ) as f1:
                    f1.write(text)

def _worker_process_chunk(args):
    """Processes a slice/chunk of the dataframe in a single CPU process."""
    df_chunk, config = args
    
    out_dir = config["path"]["raw_path"]
    sampling_rate = config["preprocessing"]["audio"]["sampling_rate"]
    max_wav_value = config["preprocessing"]["audio"]["max_wav_value"]
    cleaners = config["preprocessing"]["text"]["text_cleaners"]
    chunk_duration = 0.0

    for row in df_chunk.itertuples():
        f_path = f"data/{row.path}"
        
        # Quick check for duration
        f_dur = librosa.get_duration(path=f_path)

        if f_dur > 0:
            chunk_duration += f_dur
            base_name = os.path.splitext(os.path.basename(str(row.path)))[0]
            text = _clean_text(row.transcript, cleaners)

            spk_dir = os.path.join(out_dir, str(row.spk_id))
            os.makedirs(spk_dir, exist_ok=True)
            wav, _ = librosa.load(f_path, sr=sampling_rate)
            
            # Avoid division by zero if wav contains all zeros
            max_val = np.max(np.abs(wav))
            if max_val > 0:
                wav = (wav / max_val) * max_wav_value

            wavfile.write(
                os.path.join(spk_dir, f"{base_name}.wav"),
                sampling_rate,
                wav.astype(np.int16),
            )

            with open(os.path.join(spk_dir, f"{base_name}.lab"), "w") as f1:
                f1.write(text)

    return chunk_duration

def prepare_align_emotional(config, parquet_file_path: str, num_workers: int = 8):
    df = pd.read_parquet(parquet_file_path)

    #Even split
    df_chunks = [df.iloc[i::num_workers] for i in range(num_workers)]
    tasks = [(chunk, config) for chunk in df_chunks]

    total_duration = 0.0
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(_worker_process_chunk, task) for task in tasks]
        
        # tqdm wraps as_completed to update progress as tasks complete
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
            total_duration += future.result()

    return total_duration

#----------------CML-TTS Processing----------------#
def process_item(item, out_dir, sampling_rate, max_wav_value, cleaners):
    """Decodes, resamples and writes a single sample (raw audio bytes from Hugging Face)."""
    spk_dir = os.path.join(out_dir, str(item["speaker_id"]))
    wav_path = os.path.join(spk_dir, f"{item['basename']}.wav")
    lab_path = os.path.join(spk_dir, f"{item['basename']}.lab")

    # Already written by an earlier (interrupted) run, the .lab is written last
    if os.path.exists(wav_path) and os.path.exists(lab_path):
        return

    wav, src_sr = sf.read(io.BytesIO(item["bytes"]), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    # If no audio
    if len(wav) == 0:
        return

    if src_sr != sampling_rate:
        wav = librosa.resample(wav, orig_sr=src_sr, target_sr=sampling_rate)
    text = _clean_text(item["text"], cleaners)

    os.makedirs(spk_dir, exist_ok=True)

    # Audio normalization
    max_val = np.max(np.abs(wav))
    if max_val > 0:
        wav = (wav / max_val) * max_wav_value

    # Write WAV file
    wavfile.write(wav_path, sampling_rate, wav.astype(np.int16))

    # Write LAB transcript file
    with open(lab_path, "w", encoding="utf-8") as f:
        f.write(text)


def _worker_process_batch(batch_items, config):
    """Processes a list of items within a worker process."""
    out_dir = config["path"]["raw_path"]
    sampling_rate = config["preprocessing"]["audio"]["sampling_rate"]
    max_wav_value = config["preprocessing"]["audio"]["max_wav_value"]
    cleaners = config["preprocessing"]["text"]["text_cleaners"]
    for item in batch_items:
        process_item(item, out_dir, sampling_rate, max_wav_value, cleaners)


def prepare_align_huggingface(config, batch_size=64):
    """
    Streams a Hugging Face dataset (e.g. CML-TTS) and writes it as <speaker>/<basename>.wav/.lab.
    The stream is read in the main process, workers decode/resample/write small batches.
    At most 2 * num_workers batches are in flight, so memory stays flat.
    """
    hf_config = config["huggingface"]
    num_workers = hf_config["num_workers"]
    min_levenshtein = hf_config["min_levenshtein"] or 0.0
    max_samples = hf_config["max_samples"] or float("inf")
    max_seconds = (hf_config["max_hours"] or float("inf")) * 3600

    print(f"Streaming {hf_config['name']} ({hf_config['config']}, {hf_config['split']}) ...")
    load_dotenv()
    ds = load_dataset(
        hf_config["name"],
        hf_config["config"],
        split=hf_config["split"],
        streaming=True,
        token=os.getenv("HF_TOKEN"),
    )
    # Keep the encoded bytes, decoding happens in the workers
    ds = ds.cast_column("audio", Audio(decode=False))

    total_duration = 0.0
    n_samples = 0
    n_filtered = 0
    batch = []
    pending = set()
    with ProcessPoolExecutor(max_workers=num_workers) as executor, \
            tqdm(desc="Processing", unit="utt") as pbar:
        for item in ds:
            if n_samples >= max_samples or total_duration >= max_seconds:
                break
            # Low similarity between text and wav2vec transcript -> bad text/audio match
            if item["levenshtein"] < min_levenshtein:
                n_filtered += 1
                continue

            batch.append({
                "bytes": item["audio"]["bytes"],
                "basename": os.path.splitext(os.path.basename(item["audio"]["path"]))[0],
                "speaker_id": item["speaker_id"],
                "text": item["text"],
            })
            n_samples += 1
            total_duration += item["duration"]

            if len(batch) == batch_size:
                pending.add(executor.submit(_worker_process_batch, batch, config))
                pbar.update(len(batch))
                batch = []
                if len(pending) >= 2 * num_workers:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()

        if batch:
            pending.add(executor.submit(_worker_process_batch, batch, config))
            pbar.update(len(batch))
        for future in as_completed(pending):
            future.result()

    print(f"Kept {n_samples} utterances, filtered {n_filtered} (levenshtein < {min_levenshtein})")
    return total_duration


#----------------CML-TTS: maximum number of speakers----------------#
# Two streamed passes over the parquet shards of the Hub repo, nothing is downloaded to disk:
#   1. metadata (speaker_id, duration, levenshtein) via HTTP range requests on the column chunks
#      (~1 KB per utterance instead of the audio)
#   2. audio only of the row groups that contain selected utterances
META_COLUMNS = ["speaker_id", "duration", "levenshtein"]


def _hf_parquet_files(fs, hf_config):
    pattern = f"datasets/{hf_config['name']}/{hf_config['config']}/{hf_config['split']}-*.parquet"
    files = sorted(fs.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No parquet shards found for {pattern}")
    return files


def _read_file_metadata(fs, path):
    """ (row, row_group, speaker_id, duration, levenshtein) of every utterance in one shard. """
    with fs.open(path, "rb", cache_type="none") as fh:
        pf = pq.ParquetFile(fh)
        table = pf.read(columns=META_COLUMNS)
        sizes = [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)]
    return pd.DataFrame({
        "row": np.arange(table.num_rows),
        "row_group": np.repeat(np.arange(len(sizes)), sizes),
        **table.to_pydict(),
    })


def load_hf_metadata(config, fs, files):
    """ Metadata of all shards, cached as a small CSV next to raw_path (a few MB, no audio). """
    hf_config = config["huggingface"]
    cache_path = os.path.join(
        os.path.dirname(os.path.normpath(config["path"]["raw_path"])),
        f"metadata_{hf_config['config']}_{hf_config['split']}.csv",
    )
    if os.path.exists(cache_path):
        meta = pd.read_csv(cache_path)
        if "row_group" in meta.columns:
            print(f"Metadata from cache {cache_path}")
            return meta
        print(f"Cache {cache_path} has no row_group column, reading the metadata again")

    print(f"Reading metadata of {len(files)} shards (streamed, no audio) ...")
    with ThreadPoolExecutor(max_workers=hf_config.get("num_download_threads", 8)) as executor:
        futures = {executor.submit(_read_file_metadata, fs, f): f for f in files}
        parts = []
        for future in tqdm(as_completed(futures), total=len(futures), desc="Metadata", unit="shard"):
            part = future.result()
            part.insert(0, "file", os.path.basename(futures[future]))
            parts.append(part)
    meta = pd.concat(parts).sort_values(["file", "row"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    meta.to_csv(cache_path, index=False)
    print(f"Metadata cached in {cache_path}")
    return meta


def water_fill_cap(totals, budget):
    """
    Largest per-speaker cap C with sum(min(total, C)) <= budget. Speakers below C keep all of their data,
    the rest of the budget is split evenly among the bigger speakers. inf if everything fits.
    """
    totals = np.sort(np.asarray(totals, dtype=np.float64))
    if totals.sum() <= budget:
        return float("inf")
    # Speakers i.. are capped: budget = sum(totals[:i]) + C * (n - i), with totals[i-1] <= C <= totals[i]
    n = len(totals)
    below = np.concatenate([[0.0], np.cumsum(totals)[:-1]])
    caps = (budget - below) / (n - np.arange(n))
    i = np.nonzero(caps <= totals)[0][0]
    return float(caps[i])


def select_max_speakers(meta, hf_config):
    """
    Keeps every speaker that passes the filters and spreads max_hours (and max_samples) as evenly as
    possible across them.
    The shards are shuffled (~20 speakers per row group of 100 utterances), so the small speakers alone
    touch almost every row group. max_shards limits the streamed data (the first shards are a random
    sample). Speakers are filled from small to big, a big speaker prefers row groups that are already
    streamed for the speakers before it, then the row groups with most of its utterances.
    """
    rng = np.random.default_rng(hf_config.get("seed", 1234))
    min_lev = hf_config["min_levenshtein"] or 0.0
    min_dur = hf_config.get("min_duration") or 0.0
    max_dur = hf_config.get("max_duration") or float("inf")
    min_utts = hf_config.get("min_utts_per_speaker") or 1
    max_seconds = (hf_config["max_hours"] or float("inf")) * 3600
    max_samples = hf_config["max_samples"] or float("inf")

    if hf_config.get("max_shards"):
        meta = meta[meta["file"].isin(sorted(meta["file"].unique())[:hf_config["max_shards"]])]
    keep = (meta["levenshtein"] >= min_lev) & meta["duration"].between(min_dur, max_dur)
    print(f"{len(meta)} utterances, {meta['speaker_id'].nunique()} speakers, "
          f"{meta['duration'].sum() / 3600:.1f} h; filters (levenshtein >= {min_lev}, "
          f"duration in [{min_dur}, {max_dur}] s) drop {(~keep).sum()} utterances")
    meta = meta[keep]
    # A speaker needs a second utterance as reference (DatasetFull picks one of the same speaker)
    counts = meta["speaker_id"].value_counts()
    meta = meta[meta["speaker_id"].isin(counts[counts >= min_utts].index)]
    print(f"Dropped {(counts < min_utts).sum()} speakers with < {min_utts} utterances")

    meta = meta.assign(block=meta.groupby(["file", "row_group"]).ngroup(), rand=rng.random(len(meta)))
    n_blocks_total = meta["block"].nunique()
    groups = meta.groupby("speaker_id")
    seconds_cap = water_fill_cap(groups["duration"].sum().values, max_seconds)
    count_cap = water_fill_cap(groups.size().values, max_samples)

    streamed = np.zeros(meta["block"].max() + 1, dtype=bool)
    parts = []
    for _, utts in sorted(groups, key=lambda g: g[1]["duration"].sum()):
        utts = utts.assign(
            new_block=~streamed[utts["block"].values],
            own=-utts.groupby("block")["block"].transform("size"),
        ).sort_values(["new_block", "own", "rand"])
        # An utterance is taken while the speaker stays within both caps
        utts = utts[(utts["duration"].cumsum() <= seconds_cap) & (np.arange(1, len(utts) + 1) <= count_cap)]
        streamed[utts["block"].values] = True
        parts.append(utts)
    selected = pd.concat(parts).drop(columns=["block", "rand", "new_block", "own"])
    # A speaker whose first utterance is already longer than the cap would get nothing
    selected = selected[selected["speaker_id"].map(selected["speaker_id"].value_counts()) >= min_utts]
    if selected.empty:
        raise ValueError(f"No utterances selected: the per-speaker cap ({seconds_cap:.1f} s) is shorter than "
                         f"the utterances, raise max_hours / max_samples")

    print(f"Pass 2 streams {streamed.sum()} of {n_blocks_total} row groups")
    per_spk = selected.groupby("speaker_id")["duration"].sum() / 3600
    print(f"Selected {len(selected)} utterances, {selected['duration'].sum() / 3600:.1f} h, "
          f"{len(per_spk)} speakers (cap {seconds_cap / 3600:.2f} h / {count_cap} utt per speaker); "
          f"hours per speaker min {per_spk.min():.2f}, median {per_spk.median():.2f}, max {per_spk.max():.2f}")
    return selected.sort_values(["file", "row"]).reset_index(drop=True)


def _read_selected_rows(fs, path, rows):
    """ Audio, text and speaker of the given rows of one shard, reads only the row groups that hold them. """
    with fs.open(path, "rb", cache_type="none") as fh:
        pf = pq.ParquetFile(fh)
        bounds = np.cumsum([0] + [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])
        rows = np.asarray(rows)
        items = []
        for rg in range(pf.num_row_groups):
            local = rows[(rows >= bounds[rg]) & (rows < bounds[rg + 1])] - bounds[rg]
            if len(local) == 0:
                continue
            table = pf.read_row_group(rg, columns=["audio", "text", "speaker_id", "duration"]).take(local)
            for row in table.to_pylist():
                items.append({
                    "bytes": row["audio"]["bytes"],
                    "basename": os.path.splitext(os.path.basename(row["audio"]["path"]))[0],
                    "speaker_id": row["speaker_id"],
                    "duration": row["duration"],
                    "text": row["text"],
                })
    return items


def prepare_align_huggingface_max_speakers(config, batch_size=64):
    """
    Like prepare_align_huggingface, but selects the utterances first (select_max_speakers) so that
    the hour budget covers as many speakers as possible. Shards are read by num_download_threads
    threads (at most 2 * threads shards in memory), workers decode/resample/write.
    """
    hf_config = config["huggingface"]
    load_dotenv()
    fs = HfFileSystem(token=os.getenv("HF_TOKEN"))
    files = _hf_parquet_files(fs, hf_config)

    selected = select_max_speakers(load_hf_metadata(config, fs, files), hf_config)
    selection_path = os.path.join(os.path.dirname(os.path.normpath(config["path"]["raw_path"])),
                                  "selection.csv")
    selected.to_csv(selection_path, index=False)
    print(f"Selection written to {selection_path}")

    by_file = {os.path.basename(f): f for f in files}
    rows_per_file = selected.groupby("file")["row"].apply(list)
    expected = selected.set_index(["file", "row"])[["speaker_id", "duration"]]
    n_threads = hf_config.get("num_download_threads", 8)

    total_duration = 0.0
    with ThreadPoolExecutor(max_workers=n_threads) as downloader, \
            ProcessPoolExecutor(max_workers=hf_config["num_workers"]) as executor, \
            tqdm(total=len(selected), desc="Processing", unit="utt") as pbar:
        todo = list(rows_per_file.items())
        reading = {}
        writing = set()
        while todo or reading:
            while todo and len(reading) < 2 * n_threads:
                name, rows = todo.pop(0)
                reading[downloader.submit(_read_selected_rows, fs, by_file[name], rows)] = (name, rows)
            done, _ = wait(reading, return_when=FIRST_COMPLETED)
            for future in done:
                name, rows = reading.pop(future)
                items = future.result()
                # The rows must still be the utterances of the metadata pass (shards changed on the Hub?)
                for row, item in zip(rows, items):
                    spk, dur = expected.loc[(name, row)]
                    if item["speaker_id"] != spk or abs(item["duration"] - dur) > 1e-6:
                        raise RuntimeError(f"{name} row {row} differs from the cached metadata, "
                                           f"delete the metadata CSV and rerun")
                total_duration += sum(item["duration"] for item in items)
                for i in range(0, len(items), batch_size):
                    writing.add(executor.submit(_worker_process_batch, items[i:i + batch_size], config))
                pbar.update(len(items))
            # Keep the queue of written batches short, otherwise the audio piles up in memory
            while len(writing) >= 4 * hf_config["num_workers"]:
                finished, writing = wait(writing, return_when=FIRST_COMPLETED)
                for future in finished:
                    future.result()
        for future in as_completed(writing):
            future.result()

    return total_duration


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c", "--config", required=True,
        type=str, help="path to preprocess.yaml"
    )
    parser.add_argument(
        "-s", "--source", default="libritts",
        choices=["libritts", "parquet", "huggingface"],
        type=str, help="libritts: local LibriTTS folder, parquet: emotional parquet file, "
                       "huggingface: stream the dataset from the 'huggingface' config section"
    )
    parser.add_argument(
        "-p", "--parquet_file_path", required=False,
        type=str, help="path to final parquet file (source parquet)"
    )
    args = parser.parse_args()

    config = yaml.load(open(args.config, "r"), Loader=yaml.FullLoader)

    if args.source == "parquet":
        t_dur = prepare_align_emotional(config, args.parquet_file_path)
        print(f"Dataset has {t_dur / 3600} hours of audio!")
    elif args.source == "huggingface":
        if config["huggingface"].get("selection", "stream") == "max_speakers":
            t_dur = prepare_align_huggingface_max_speakers(config)
        else:
            t_dur = prepare_align_huggingface(config)
        print(f"Dataset has {t_dur / 3600} hours of audio!", flush=True)
        # HF streaming leaves a pyarrow thread behind that aborts the interpreter shutdown
        # (core dump, exit 134), which would stop the pipeline. All files are written and closed here.
        os._exit(0)
    else:
        prepare_align(config)
