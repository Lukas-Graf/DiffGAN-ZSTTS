"""
Merges the meta files (speakers.json, stats.json) of the datasets of a multilingual
train.yaml (dataset.sources / dataset.val_sources) into one meta dir for model.yaml.

- speakers.json: "<language>_<speaker>" -> ID, in the order of the sources. The IDs are the
  ones DatasetFull uses (speaker_offsets), so classifier and discriminator get one class per speaker.
- speakers_val.json: the same for the validation sources ("<language>-dev_<speaker>"),
  only for reference, the model never sees these IDs as classes.
- stats.json: min/max = union over the sources (pitch/energy bins of the variance adaptor).
  Pitch/energy stay normalized per dataset (preprocessing), so mean/std differ per language:
  they are kept under "per_language"; the top-level mean/std are the first source's (plots only).

Run via -> python data/merge_meta.py -t config/libri-cml-joint/train.yaml -o data/meta/libri-cml-joint
@author: Lukas Graf
"""
import os
import json
import argparse

import yaml


def load_meta(meta_path: str, name: str) -> dict:
    with open(os.path.join(meta_path, name), encoding="utf-8") as f:
        return json.load(f)


def merge_speakers(sources: list[dict], suffix: str = "") -> dict:
    """ Speaker maps of all sources with consecutive IDs (offset = speakers before) """
    merged, offset = {}, 0
    for source in sources:
        speakers = load_meta(source["meta"], "speakers.json")
        for spk, idx in speakers.items():
            merged[f"{source['language']}{suffix}_{spk}"] = idx + offset
        offset += len(speakers)
    return merged


def merge_stats(sources: list[dict]) -> dict:
    """ stats.json format: [min, max, mean, std] for pitch and energy """
    per_language = {s["language"]: load_meta(s["meta"], "stats.json") for s in sources}
    merged = {"per_language": per_language}
    first = per_language[sources[0]["language"]]
    for key in ("pitch", "energy"):
        merged[key] = [
            min(stats[key][0] for stats in per_language.values()),
            max(stats[key][1] for stats in per_language.values()),
            first[key][2],
            first[key][3],
        ]
    return merged


def write_json(out_dir: str, name: str, data: dict):
    with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-t", "--train_config", type=str, required=True, help="path to train.yaml")
    parser.add_argument("-o", "--out_dir", type=str, required=True, help="meta_jsons_path of model.yaml")
    args = parser.parse_args()

    with open(args.train_config, encoding="utf-8") as f:
        ds_config = yaml.load(f, Loader=yaml.FullLoader)["dataset"]

    os.makedirs(args.out_dir, exist_ok=True)
    speakers = merge_speakers(ds_config["sources"])
    stats = merge_stats(ds_config["sources"])
    write_json(args.out_dir, "speakers.json", speakers)
    write_json(args.out_dir, "stats.json", stats)
    print(f"speakers.json: {len(speakers)} speakers")
    for source in ds_config["sources"]:
        n = sum(k.startswith(source["language"] + "_") for k in speakers)
        print(f"  {source['language']}: {n} ({source['name']})")
    print(f"stats.json: pitch {stats['pitch'][:2]}, energy {stats['energy'][:2]} (min, max)")

    # speakers_val.json is only for reference: skipped until every val meta dir exists
    missing = [s["meta"] for s in ds_config.get("val_sources", [])
               if not os.path.exists(os.path.join(s["meta"], "speakers.json"))]
    if missing:
        print(f"speakers_val.json skipped, missing meta: {missing} -> rerun after preprocessing")
    elif ds_config.get("val_sources"):
        val_speakers = merge_speakers(ds_config["val_sources"], suffix="-dev")
        write_json(args.out_dir, "speakers_val.json", val_speakers)
        print(f"speakers_val.json: {len(val_speakers)} speakers")
