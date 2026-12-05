"""
Script that loads a dataset from kaggle

Written in pylint standard
@author: Lukas Graf
"""
import os
import yaml
import argparse
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
import kagglehub
from datasets import load_dataset
from torchaudio.datasets.libritts import LIBRITTS

def load_kaggle_data(datasets_file_path: str):
    """
    Load a dataset from kaggle

    Parameters:
        dataset_name (str): Name of the dataset
    """
    with open(datasets_file_path, "r", encoding="utf-8") as f:
        datasets = yaml.load(f, Loader=yaml.FullLoader)
    
    dataset_names = [
        info["path"] 
        for info in datasets["en"]["emotional"].values()
    ]

    def download_dataset(handle):
        print(f"Starting download: {handle}")
        path = kagglehub.dataset_download(
            handle, output_dir=f"./data/{handle.split('/')[-1]}"
        )
        print(f"Finished download: {handle} -> {path}")
        return path

    workers = min(len(dataset_names), 8) or 1
    with ThreadPoolExecutor(max_workers=workers) as executer:
        results = list(executer.map(download_dataset, dataset_names))

    return results


def load_pytorch_data(dataset_name: str):
    """
    Load a dataset from pytorch

    Paramers:
        dataset_name (str): Name of the dataset
    """
    _dataset = LIBRITTS(
        root="./data",
        url=dataset_name,
        download=True
    )
    return _dataset


def load_huggingface_data(dataset_name: str, split: str ="train"):
    load_dotenv()
    HF_TOKEN = os.getenv("HF_TOKEN")
    ds = load_dataset(
        dataset_name,
        "german",
        split=split,
        token=HF_TOKEN
    )
    return ds

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-s",
        "--source",
        choices=["pytorch", "kaggle", "huggingface"],
        type=str,
        required=True,
        help="Source of the dataset"
    )
    parser.add_argument(
        "-d",
        "--dataset_name",
        required=True,
        type=str,
        help="Name of the dataset you want to download"
    )
    parser.add_argument(
        "-f",
        "--file_datasets_path",
        type=str,
        help="Path to the yaml with the datasets declaration"
    )
    args = parser.parse_args()
    s_name = args.source
    d_name = args.dataset_name
    f_name = args.file_datasets_path

    if s_name == "pytorch":
        _data = load_pytorch_data(d_name)
    elif s_name == "kaggle":
        data_paths = load_kaggle_data(
            f_name
        )
    elif s_name == "huggingface":
        # python data/load_data.py -s huggingface -d ylacombe/cml-tts
        ds = load_huggingface_data(dataset_name=d_name)
        print(ds)
    else:
        raise ValueError(f"Argument {s_name} is not known!")

    print("Downloads finished!")
