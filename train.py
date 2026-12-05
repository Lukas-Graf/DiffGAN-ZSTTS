"""
Starting script for the training pipeline.
Written in pylint standard.

@author: Lukas Graf
"""
import os
import argparse
from typing import Any

import yaml
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from modules.CollateFN import Collate_FN
from modules.Dataset import DatasetFull
from modules.Loss import Loss
from utils.model import (get_models, evaluate, synth_one_sample, save_step, get_vocoder,
                         generator_inputs, discriminate, discriminator_loss, inference_clips)
from utils.tools import to_device, log, init_logger, get_train_params


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def train(user_args, configs: tuple):
    """
    Function for training the model

    Parameters:
        args (): Holds the passed arguments from the user
        configs (tuple): Holds preprocessing, model and training config

    Returns:
        None: Only prints statements
    """
    print("Prepare configs ...\n")
    preprocess_config, model_config, train_config = configs

    # Load vocoder -> hifigan here
    print("Load vocoder ... (HIFIGAN)")
    vocoder = get_vocoder(model_config)

    # Load datasets
    max_ref_len = model_config["max_seq_len"]
    _, train_loader = prep_dataloaders(train_config, preprocess_config, True, "train", max_ref_len)
    # Validation sets only have the split "train"; one loader per language for per-language losses
    val_dataset, val_loaders = prep_val_loaders(train_config, preprocess_config, "train", max_ref_len)
    # Fixed texts and reference voices for the inference clips of every val step (EN, DE, cross-lingual)
    clips = inference_clips(val_dataset, max_ref_len)
    
    # Init logger
    train_logger, val_logger, train_log_path, val_log_path = init_logger(train_config)

    # Load models and loss
    generator, discriminator, optimizer_g, optimizer_d, scheduler_g, scheduler_d = get_models(
        preprocess_config, model_config, train_config,
        DEVICE, user_args.restore_step, train=True, init_from=user_args.init_from
    )
    loss_fn = Loss(preprocess_config, model_config).to(DEVICE)

    # train params
    t_params = get_train_params(train_config, user_args)
    grad_clip_thresh = train_config["grad_clip_thresh"]
    step = t_params["step"]
    while True:
        print(f"\nEpoch: {t_params['epoch']}")
        print(60*"-")
        for batch in train_loader:
            batch = to_device(batch, DEVICE)
            is_warmup = step <= t_params["warmup"]

            # Generator forward
            pred_gen: dict[str, Any] = generator(**generator_inputs(batch))

            # Update Discriminator with detached generator outputs (L_D, Eq. 18)
            d_real = d_fake = None
            if not is_warmup:
                loss_d = discriminator_loss(
                    loss_fn, *discriminate(discriminator, batch, pred_gen, detach=True)
                )
                optimizer_d.zero_grad()
                loss_d.backward()
                nn.utils.clip_grad_norm_(discriminator.parameters(), grad_clip_thresh)
                optimizer_d.step()
                scheduler_d.step()

                # Discriminator outputs with gradients into the generator for L_adv / L_fm
                d_real, d_fake = discriminate(discriminator, batch, pred_gen)

            # Update Generator (L_G, Eq. 11)
            loss_g, loss_dict = loss_fn(batch, pred_gen, d_real, d_fake)
            if not is_warmup:
                loss_dict["d_loss"] = loss_d.item()
            optimizer_g.zero_grad()
            loss_g.backward()
            nn.utils.clip_grad_norm_(generator.parameters(), grad_clip_thresh)
            optimizer_g.step()
            scheduler_g.step()

            if step % t_params["save_step"] == 0:
                save_step(
                    step, {"generator":generator, "discriminator":discriminator},
                    {"generator":optimizer_g, "discriminator":optimizer_d},
                    {"generator":scheduler_g, "discriminator":scheduler_d},
                    train_config, is_warmup
                )
            
            if step % t_params["val_step"] == 0:
                # Pass models tuple to evaluate
                models = (generator, discriminator, loss_fn)
                message = evaluate(
                    models, val_loaders, step, val_logger,
                    preprocess_config, model_config, is_warmup, vocoder, inference=clips
                )

                with open(os.path.join(val_log_path, "log.txt"), "a") as f:
                    f.write(message + "\n")
                print(message)

            if step % t_params["synth_step"] == 0:
                _meta_dict: dict = synth_one_sample(
                    batch,
                    pred_gen,
                    vocoder,
                    preprocess_config,
                    model_config,
                    train_logger,
                    step,
                    "Training"
                )

            if step % t_params["log_step"] == 0:
                formatted_losses = " | ".join(
                    [f"{k}: {v:.2f}" for k, v in loss_dict.items()]
                )
                message = f"Training Step {step}: {formatted_losses}"

                with open(os.path.join(train_log_path, "log.txt"), "a") as f:
                    f.write(f"{message}\n")
                print(message)
                log(train_logger, step, losses=loss_dict)
                train_logger.add_scalar("LR/generator", scheduler_g.get_last_lr()[0], step)
                train_logger.add_scalar("LR/discriminator", scheduler_d.get_last_lr()[0], step)

            if step == t_params["total_step"]:
                return
            step += 1

        t_params["epoch"] += 1


def prep_dataloaders(train_config, preprocess_config,
                     train: bool, split: str, max_ref_len=None):
    print(f"Initializing {'train' if train else 'validation'} loader ...")
    # Multilingual: list of sources (merged, speaker IDs shifted), else a single HF name
    ds_config = train_config["dataset"]
    if train:
        sources = ds_config.get("sources", ds_config.get("name"))
    else:
        sources = ds_config.get("val_sources", ds_config.get("val_name"))
    batch_size = ds_config["batch_size"]

    dataset = DatasetFull(
        sources, preprocess_config,
        split=split
    )

    collate_fn = Collate_FN(sort=train, max_ref_len=max_ref_len)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=2,
        drop_last=train,
        collate_fn=collate_fn
    )

    return dataset, loader

def prep_val_loaders(train_config, preprocess_config, split: str, max_ref_len=None):
    """
    Validation: one merged DatasetFull (same speaker IDs as a single loader) and one DataLoader
    per source language (rows of dataset.source_ranges), so the losses can be logged per language.
    """
    dataset, _ = prep_dataloaders(train_config, preprocess_config, False, split, max_ref_len)
    collate_fn = Collate_FN(sort=False, max_ref_len=max_ref_len)
    loaders = {
        language: DataLoader(
            Subset(dataset, range(start, end)),
            batch_size=train_config["dataset"]["batch_size"],
            shuffle=False,
            num_workers=2,
            drop_last=False,
            collate_fn=collate_fn,
        )
        for language, start, end in dataset.source_ranges
    }
    return dataset, loaders

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore_step", type=int, default=0)
    parser.add_argument(
        "--init_from",
        type=str,
        default=None,
        help="dir with generator_init/discriminator_init.pth.tar (utils/convert_checkpoint.py), "
             "loads the weights and starts at step 0 with fresh optimizers",
    )
    parser.add_argument(
        "-p",
        "--preprocess_config",
        type=str,
        required=True,
        help="path to preprocess.yaml",
    )
    parser.add_argument(
        "-m", "--model_config", type=str, required=True, help="path to model.yaml"
    )
    parser.add_argument(
        "-t", "--train_config", type=str, required=True, help="path to train.yaml"
    )
    args = parser.parse_args()

    # Read Configs
    p_config = yaml.load(
        open(args.preprocess_config, "r", encoding="utf-8"),
        Loader=yaml.FullLoader
    )
    m_config = yaml.load(
        open(args.model_config, "r", encoding="utf-8"),
        Loader=yaml.FullLoader
    )
    t_config = yaml.load(
        open(args.train_config, "r", encoding="utf-8"),
        Loader=yaml.FullLoader
    )
    configs_tuple = (p_config, m_config, t_config)

    train(args, configs_tuple)
    # python train.py -p config/libri-360/preprocess.yaml -m config/libri-360/model.yaml -t config/libri-360/train.yaml --restore_step 45000
