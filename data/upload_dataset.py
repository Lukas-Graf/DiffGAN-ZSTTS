"""
Code to upload a dataset to huggingface
"""
import os
import json
import argparse

from numpy import load
from dotenv import load_dotenv
from datasets import Dataset, DatasetDict
from huggingface_hub import HfApi

"""
Emotion should be added at the sample as an extra column for the emotional datasets
"""


def build_dataset(path: str, filename: str):
    # Load txt files
    basename, speaker, text, raw_text = get_data_txt(path, filename)
    print(f"{filename.split('.')[0].upper()} SPLIT: {len(basename)}\n")

    # Load speakers
    with open(
        os.path.join(path, "speakers.json"),
        encoding="utf-8"
    ) as f:
        spk_map = json.load(f)

    for b_name, spk, t, rt in zip(basename, speaker, text, raw_text):
        sample = {
            "id": b_name,
            "speaker": spk_map[spk],
            "text": t,
            "raw_text": rt,
            "emotion": None,
            "mel": None,
            "pitch": None,
            "energy": None,
            "duration": None,
        }

        for key in ["mel", "pitch", "energy", "duration"]:
            sample[key] = load(
                os.path.join(
                    path,
                    key,
                    f"{spk}-{key}-{b_name}.npy"
                )
            )

        yield sample


def get_data_txt(path: str, filename: str):
    with open(
        os.path.join(path, filename)
        , "r", encoding="utf-8"
    ) as f:
        base_name = []
        speaker = []
        text = []
        raw_text = []
        for line in f.readlines():
            n, s, t, r = line.strip("\n").split("|")
            base_name.append(n)
            speaker.append(s)
            text.append(t)
            raw_text.append(r)
    
    return base_name, speaker, text, raw_text


if __name__ == "__main__":
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    user = os.getenv("HF_USER")
    api = HfApi(token=hf_token)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-n", "--repo_name", type=str, required=True,
        help="Name of the repo where files should be saved"
    )
    parser.add_argument(
        "-p", "--path_dataset", type=str, required=True,
        help="Path to the preprocessed dataset"
    )
    args = parser.parse_args()
    # Create remote dataset repo
    repo_name = args.repo_name
    api.create_repo(
        repo_id = f"{user}/{repo_name}",
        repo_type = "dataset",
        private = True,
        exist_ok = True
    )

    # Create dataset itself
    PATH: str = args.path_dataset
    dataset = DatasetDict({
        "train": Dataset.from_generator(
            build_dataset,
            gen_kwargs={"path": PATH, "filename": "train.txt"}
        ),
        # "validation": Dataset.from_generator(
        #     build_dataset,
        #     gen_kwargs={"path": PATH, "filename": "val.txt"}
        # )
    })
    dataset.push_to_hub(f"{user}/{repo_name}")

    # Upload meta information
    json_files = ["speakers.json", "stats.json"]
    for json_file in json_files:
        api.upload_file(
            path_or_fileobj=f"{PATH}/{json_file}",
            path_in_repo=json_file,
            repo_id=f"{user}/{repo_name}",
            repo_type="dataset",
        )
