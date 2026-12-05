"""
This script is for batch synthesizing only
"""
import os
import argparse

import torch
import yaml
from scipy.io import wavfile
from torch.utils.data import DataLoader
from dotenv import load_dotenv

from utils.tools import to_device
from utils.model import get_models, get_vocoder, synth_samples, generator_inputs
from modules.Dataset import DatasetVal

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def synthesize(generator, configs, vocoder, batchs, control_values):
    preprocess_config, _model_config, _train_config = configs
    pitch_control, energy_control, duration_control = control_values
    sample_rate = preprocess_config["preprocessing"]["audio"]["sampling_rate"]

    idx = 0 # global counter, the same reference wav can appear in several batches
    for batch in batchs:
        batch = to_device(batch, DEVICE)
        basenames = batch["ids"]

        with torch.no_grad():
            # Forward
            pred_gen = generator(
                **generator_inputs(batch),
                p_control=pitch_control,
                e_control=energy_control,
                d_control=duration_control
            )
            wavs = synth_samples(
                pred_gen,
                preprocess_config,
                vocoder
            )

        # Save every batch, not only the last one
        for basename, audio in zip(basenames, wavs):
            file_path = f"{basename.split('.')[0]}_{idx}.wav"
            wavfile.write(file_path, sample_rate, audio)
            print(f"Gespeichert: {file_path}")
            idx += 1


if __name__ == "__main__":
    from huggingface_hub import login
    load_dotenv()
    HF_TOKEN = os.getenv("HF_TOKEN")
    login(token=HF_TOKEN)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--restore_step",
        type=int,
        required=True,
        help="Model step you want to load"
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="path to validation.txt; lines ref_audio_path|text[|language], language: en, de",
    )
    parser.add_argument(
        "-p", "--preprocess_config", type=str,required=True,help="path to preprocess.yaml"
    )
    parser.add_argument(
        "-m", "--model_config", type=str, required=True, help="path to model.yaml"
    )
    parser.add_argument(
        "-t", "--train_config", type=str, required=True, help="path to train.yaml"
    )
    parser.add_argument(
        "--pitch_control",
        type=float,
        default=1.0,
        help="control the pitch of the whole utterance, larger value for higher pitch",
    )
    parser.add_argument(
        "--energy_control",
        type=float,
        default=1.0,
        help="control the energy of the whole utterance, larger value for larger volume",
    )
    parser.add_argument(
        "--duration_control",
        type=float,
        default=1.0,
        help="control the speed of the whole utterance, larger value for slower speaking rate",
    )
    args = parser.parse_args()

    # Read Config
    preprocess_config = yaml.load(open(args.preprocess_config, "r"), Loader=yaml.FullLoader)
    model_config = yaml.load(open(args.model_config, "r"), Loader=yaml.FullLoader)
    train_config = yaml.load(open(args.train_config, "r"), Loader=yaml.FullLoader)
    configs = (preprocess_config, model_config, train_config)

    # Get model
    generator, _discriminator = get_models(
        preprocess_config, model_config, train_config,
        DEVICE, args.restore_step, train=False
    )
    generator.eval()

    # Load vocoder
    vocoder = get_vocoder(model_config)

    # Get dataset
    dataset = DatasetVal(args.source, preprocess_config, max_ref_len=model_config["max_seq_len"])
    batchs = DataLoader(
        dataset,
        batch_size=min(dataset.__len__(), 8),
        collate_fn=dataset.collate_fn,
    )
    control_values = args.pitch_control, args.energy_control, args.duration_control
    synthesize(generator, configs, vocoder, batchs, control_values)
    # python synthesize.py --restore_step 165000 --source data/validation/validate.txt -p config/libri-360/preprocess.yaml -m config/libri-360/model.yaml -t config/libri-360/train.yaml
    # Multilingual (language per line in the source file, e.g. ref.wav|Guten Morgen.|de):
    # python synthesize.py --restore_step 100000 --source data/validation/validate.txt -p config/libri-cml-joint/preprocess.yaml -m config/libri-cml-joint/model.yaml -t config/libri-cml-joint/train.yaml
