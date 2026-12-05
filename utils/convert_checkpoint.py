"""
Converts a checkpoint to a model with a bigger vocabulary / more speakers
(e.g. English LibriTTS -> joint English + German) for a warm start.

- same shape: copied
- only dim 0 grew (phoneme embedding, phoneme/speaker classifier output, discriminator
  speaker embedding): the old rows are copied, the new rows keep their fresh initialization.
  Symbol and speaker IDs of the old model stay the same in the new one (German symbols and
  speakers are appended), so the old rows still mean the same.
- pitch_bins / energy_bins: not copied, they come from the new model's stats.json
- anything else that differs: error

Saves generator_init.pth.tar / discriminator_init.pth.tar (weights only), used by
train.py --init_from <out_dir>. Optimizer state is not converted, training starts at step 0.

Run via -> python -m utils.convert_checkpoint --ckpt_path <old ckpt dir> --step 200000
           -p <new preprocess.yaml> -m <new model.yaml> -t <new train.yaml> -o <out dir>
@author: Lukas Graf
"""
import os
import argparse

import yaml
import torch

from modules.DiffGAN_ZSTTS import Generator, Discriminator
from utils.model import weights_init

SKIP = ("pitch_bins", "energy_bins")


def transfer(old_state: dict, model: torch.nn.Module) -> dict:
    """ Copies old_state into model's state_dict, returns {key: action} """
    new_state = model.state_dict()
    report = {}
    for key, new in new_state.items():
        if key not in old_state:
            report[key] = "new"
            continue
        old = old_state[key]
        if key.endswith(SKIP):
            report[key] = "skipped"
        elif old.shape == new.shape:
            new.copy_(old)
            report[key] = "copied"
        elif old.dim() == new.dim() and old.shape[1:] == new.shape[1:] \
                and old.shape[0] < new.shape[0]:
            new[:old.shape[0]] = old
            report[key] = f"extended {old.shape[0]} -> {new.shape[0]}"
        else:
            raise ValueError(f"{key}: cannot convert {tuple(old.shape)} -> {tuple(new.shape)}")
    unused = [key for key in old_state if key not in new_state]
    if unused:
        raise ValueError(f"Keys of the old checkpoint missing in the new model: {unused}")
    model.load_state_dict(new_state)
    return report


def print_report(name: str, report: dict):
    copied = sum(action == "copied" for action in report.values())
    print(f"{name}: {copied}/{len(report)} tensors copied")
    for key, action in report.items():
        if action != "copied":
            print(f"  {key}: {action}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=str, required=True, help="ckpt dir of the old model")
    parser.add_argument("--step", type=int, required=True, help="step of the old checkpoint")
    parser.add_argument("-p", "--preprocess_config", type=str, required=True, help="new preprocess.yaml")
    parser.add_argument("-m", "--model_config", type=str, required=True, help="new model.yaml")
    parser.add_argument("-t", "--train_config", type=str, required=True, help="new train.yaml")
    parser.add_argument("-o", "--out_dir", type=str, required=True, help="dir for the *_init.pth.tar")
    args = parser.parse_args()

    configs = [
        yaml.load(open(path, "r", encoding="utf-8"), Loader=yaml.FullLoader)
        for path in (args.preprocess_config, args.model_config, args.train_config)
    ]
    p_config, m_config, t_config = configs

    # Same initialization as utils/model.py:get_models
    generator = Generator(m_config, p_config, t_config)
    discriminator = Discriminator(p_config, m_config, t_config)
    discriminator.apply(weights_init)

    os.makedirs(args.out_dir, exist_ok=True)
    for name, model in (("generator", generator), ("discriminator", discriminator)):
        old = torch.load(
            os.path.join(args.ckpt_path, f"{name}_{args.step}.pth.tar"), map_location="cpu"
        )
        with torch.no_grad():
            print_report(name, transfer(old["model"], model))
        torch.save(
            {"model": model.state_dict()}, os.path.join(args.out_dir, f"{name}_init.pth.tar")
        )
    print(f"Saved to {args.out_dir} -> train.py --init_from {args.out_dir}")
