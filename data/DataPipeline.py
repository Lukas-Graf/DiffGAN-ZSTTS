"""
Classes for processing data and creating the dataset for
model training.
Most of the code is from FastSpeech2:
    - https://github.com/ming024/FastSpeech2/blob/master/dataset.py

File written in pylint standard
@author: Lukas Graf
"""

import os
import json

import numpy as np
from torch.utils.data import Dataset

from preprocessing.text import text_to_sequence
from utils.tools import pad_1D, pad_2D, to_device


class LibriTTSDataset(Dataset):
    """
    Custom Dataset class for LibriTTS. The generated files and paths are
    based on teh preprocessing script in the root directory

    Attributes:
        filename (str): Filename in which the preprocessed dataset lies (train.txt e.g.)
        preprocess_config (dict): Config with all preprocessing infos
        train_config (dict): Config with all training infos
        sort (bool): Sorts dataset in descending order (from longest to shortest)
        drop_last (bool): Drops last part (not sure what yet)
    """
    def __init__(self, filename: str, preprocess_config: dict,
                 train_config: dict, sort=False, drop_last=False) -> None:
        self.dataset_name = preprocess_config["dataset"]
        self.preprocessed_path = preprocess_config["path"]["preprocessed_path"]
        self.cleaners = preprocess_config["preprocessing"]["text"]["text_cleaners"]
        self.batch_size = train_config["dataset"]["batch_size"]

        self.basename, self.speaker, self.text, self.raw_text = self.process_meta(
            filename
        )
        with open(
            os.path.join(self.preprocessed_path, "speakers.json"),
            encoding="utf-8"
            ) as f:
            self.speaker_map = json.load(f)

        self.sort = sort
        self.drop_last = drop_last

    def __len__(self):
        return len(self.text)

    def __getitem__(self, idx):
        basename = self.basename[idx]
        speaker = self.speaker[idx]
        speaker_id = self.speaker_map[speaker]
        raw_text = self.raw_text[idx]
        phone = np.array(text_to_sequence(self.text[idx], self.cleaners))

        sample = {
            "id": basename,
            "speaker": speaker_id,
            "text": phone,
            "raw_text": raw_text,
            "mel": None,
            "pitch": None,
            "energy": None,
            "duration": None,
        }

        for key in ["mel", "pitch", "energy", "duration"]:
            sample[key] = np.load(
                os.path.join(
                    self.preprocessed_path,
                    key,
                    f"{speaker}-{key}-{basename}.npy"
                )
            )

        return sample

    def process_meta(self, filename: str):
        """
        Opens preprocessed dataset file (.txt) and gets the metadata from it

        Parameters:
            filename (str): Filename in which the preprocessed dataset lies

        Returns:
            tuple: Name of reference Speaer, Speaker ID, Phonemes and Raw Text
        """
        with open(
            os.path.join(self.preprocessed_path, filename), "r", encoding="utf-8"
        ) as f:
            name = []
            speaker = []
            text = []
            raw_text = []
            for line in f.readlines():
                n, s, t, r = line.strip("\n").split("|")
                name.append(n)
                speaker.append(s)
                text.append(t)
                raw_text.append(r)
            return name, speaker, text, raw_text

    def reprocess(self, data, idxs):
        """
        Extracts, measures, and pads feature sequences for a single batch subset.

        Parameters:
            data (list[dict]): List of raw feature dictionaries loaded from the dataset.
            idxs (list[int]): Indices specifying which samples belong to this batch.

        Returns:
            tuple: Padded feature tensors (texts, mels, pitch, energy, duration),
            their respective sequence lengths, max lengths, and metadata.
        """
        ids = [data[idx]["id"] for idx in idxs]
        speakers = np.array([data[idx]["speaker"] for idx in idxs])
        texts = [data[idx]["text"] for idx in idxs]
        raw_texts = [data[idx]["raw_text"] for idx in idxs]
        mels = [data[idx]["mel"] for idx in idxs]
        pitches = [data[idx]["pitch"] for idx in idxs]
        energies = [data[idx]["energy"] for idx in idxs]
        durations = [data[idx]["duration"] for idx in idxs]

        text_lengths = np.array([text.shape[0] for text in texts])
        mel_lengths = np.array([mel.shape[0] for mel in mels])

        texts = pad_1D(texts)
        mels = pad_2D(mels)
        pitches = pad_1D(pitches)
        energies = pad_1D(energies)
        durations = pad_1D(durations)

        return (
            ids,
            raw_texts,
            speakers,
            texts,
            text_lengths,
            max(text_lengths),
            mels,
            mel_lengths,
            max(mel_lengths),
            pitches,
            energies,
            durations,
        )

    def collate_fn(self, data):
        """
        Groups dataset samples into length-sorted batches and processes them.

        Parameters:
            data (list[dict]): A batch of raw dataset samples retrieved by DataLoader.

        Returns:
            list[tuple]: A list of padded batch tuples output by `reprocess`, 
            ready for model ingestion.
        """
        data_size = len(data)

        if self.sort:
            len_arr = np.array([d["text"].shape[0] for d in data])
            idx_arr = np.argsort(-len_arr)
        else:
            idx_arr = np.arange(data_size)

        tail = idx_arr[len(idx_arr) - (len(idx_arr) % self.batch_size) :]
        idx_arr = idx_arr[: len(idx_arr) - (len(idx_arr) % self.batch_size)]
        idx_arr = idx_arr.reshape((-1, self.batch_size)).tolist()
        if not self.drop_last and len(tail) > 0:
            idx_arr += [tail.tolist()]

        output = []
        for idx in idx_arr:
            output.append(self.reprocess(data, idx))

        return output


if __name__ == "__main__":
    # Testing script
    import yaml

    import torch
    from torch.utils.data import DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p_config = yaml.load(
        open("./config/preprocess.yaml", "r", encoding="utf-8"), Loader=yaml.FullLoader
    )
    t_config = yaml.load(
        open("./config/train.yaml", "r", encoding="utf-8"), Loader=yaml.FullLoader
    )

    train_dataset = LibriTTSDataset(
        "train.txt", p_config, t_config, sort=True, drop_last=True
    )
    val_dataset = LibriTTSDataset(
        "val.txt", p_config, t_config, sort=False, drop_last=False
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=t_config["optimizer"]["batch_size"] * 4,
        shuffle=True,
        collate_fn=train_dataset.collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=t_config["optimizer"]["batch_size"],
        shuffle=False,
        collate_fn=val_dataset.collate_fn,
    )

    n_batch = 0
    for batchs in train_loader:
        for batch in batchs:
            to_device(batch, device)
            n_batch += 1
    print(
        f"Training set  with size {len(train_dataset)} is composed of {n_batch} batches."
    )

    n_batch = 0
    for batchs in val_loader:
        for batch in batchs:
            to_device(batch, device)
            n_batch += 1
    print(
        f"Validation set  with size {len(val_dataset)} is composed of {n_batch} batches."
    )
