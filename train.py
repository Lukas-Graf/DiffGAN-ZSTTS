"""
Starting script for the training pipeline.
Written in pylint standard.

@author: Lukas Graf
"""
import os
import argparse

import yaml
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader


from evaluate import evaluate
from data.DataPipeline import LibriTTSDataset
from modules.Loss import Loss
from utils.model import get_models
from utils.tools import to_device, detach_all, log, init_logger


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

    # Load dataset
    print("Loading training dataset ...\n")
    dataset = LibriTTSDataset(
        "train.txt", preprocess_config, train_config, sort=True, drop_last=True
    )

    batch_size = train_config["dataset"]["batch_size"]
    group_size = train_config["dataset"]["group_size"]
    assert batch_size * group_size < len(dataset)
    loader = DataLoader(
        dataset,
        batch_size=batch_size * group_size,
        shuffle=True,
        collate_fn=dataset.collate_fn,
    )

    # Init logger
    print("Initializing Loggers ...\n")
    train_logger, val_logger, train_log_path, val_log_path = init_logger(train_config)

    # Load models
    print("Initializing Models and Optimizers ...\n")
    generator, discriminator, optimizer_g, optimizer_d = get_models(
        preprocess_config, model_config, train_config,
        DEVICE, user_args.restore_step, is_training=True
    )
    loss_fn = Loss(preprocess_config).to(DEVICE)

    # train params
    epoch=1
    step = user_args.restore_step + 1
    val_step = train_config["step"]["val_step"]
    save_step = train_config["step"]["save_step"]
    log_step = train_config["step"]["log_step"]
    total_step = train_config["step"]["total_step"]

    outer_bar = tqdm(total=total_step, desc="Training", position=0)
    outer_bar.n = user_args.restore_step
    outer_bar.update()
    while True:
        inner_bar = tqdm(total=len(loader), desc="Epoch {}".format(epoch), position=1)
        for batchs in loader:
            for batch in batchs:

                batch = to_device(batch, DEVICE)
                speakers = batch[2]
                mels = batch[6]

                # Gen forw
                predictions_gen = generator(*(batch[2:]))

                # Unpack G outputs required to construct Discriminator inputs
                pred_x0 = predictions_gen[0]   # [B, T, F]
                x_t = predictions_gen[11]      # [B,T , F]
                t = predictions_gen[12]        # [B]

                # Obtain embeddings for Discriminator
                t_emb = generator.decoder.pos_emb(t)
                s_emb = generator.speaker_emb(speakers)

                # Construct real & fake x_{t-1}
                t_minus_1 = torch.clamp(t - 1, min=0)
                real_x_t_minus_1, _ = generator.diffusion_process.q_sample(x_0=mels, t=t_minus_1)
                fake_x_t_minus_1, _ = generator.diffusion_process.q_sample(x_0=pred_x0, t=t_minus_1)

                # Update Discriminator
                optimizer_d.zero_grad()

                # All inputs are B, Seq, C now
                # Detach gen output
                x_t_d = x_t.detach()
                t_emb_d = t_emb.detach()
                s_emb_d = s_emb.detach()
                fake_x_t_minus_1_d = fake_x_t_minus_1.detach()

                # Preds from discriminator
                predictions_disc_real = discriminator(x_t_d, real_x_t_minus_1, t_emb_d, s_emb_d)
                predictions_disc_fake_d = discriminator(x_t_d, fake_x_t_minus_1_d, t_emb_d, s_emb_d)

                # Compute L_D with detached predictions_gen
                predictions_gen_detached = detach_all(predictions_gen)

                _, loss_d, _ = loss_fn(
                    inputs=batch,
                    predictions_gen=predictions_gen_detached,
                    predictions_disc_real=predictions_disc_real,
                    predictions_disc_fake=predictions_disc_fake_d,
                )

                loss_d.backward()
                optimizer_d.step()

                # Update Generator
                optimizer_g.zero_grad()

                predictions_disc_fake_g = discriminator(x_t, fake_x_t_minus_1, t_emb, s_emb)
                predictions_disc_real_detached = detach_all(predictions_disc_real)

                # Compute L_G using the original
                loss_g, _, loss_dict = loss_fn(
                    inputs=batch,
                    predictions_gen=predictions_gen,
                    predictions_disc_real=predictions_disc_real_detached,
                    predictions_disc_fake=predictions_disc_fake_g,
                )

                loss_g.backward()
                optimizer_g.step()

                if step % val_step == 0:
                    # Pass models tuple to evaluate
                    models = (generator, discriminator, loss_fn)
                    message = evaluate(models, step, configs, val_logger, vocoder=None)

                    with open(os.path.join(val_log_path, "log.txt"), "a") as f:
                        f.write(message + "\n")
                    
                    outer_bar.write(message)

                if step % log_step == 0:
                    losses = [l for l in loss_dict.values()]
                    message1 = f"Step {step}/{total_step}, "
                    message2 = f"Generator Loss: {losses[0]}, Discriminator Loss: {losses[1]}, Mel Reconstruction Loss {losses[6]}"

                    with open(os.path.join(train_log_path, "log.txt"), "a") as f:
                        f.write(message1 + message2 + "\n")

                    outer_bar.write(message1 + message2)

                    log(train_logger, step, losses=losses)

                if step % save_step == 0:
                    # Save generator only i think?
                    torch.save(
                        {
                            "model": generator.state_dict(),
                            "optimizer": optimizer_g.state_dict()
                        },
                        os.path.join(
                            train_config["path"]["ckpt_path"],
                            f"generator_{step}.pth.tar"
                        )
                    )

                    # Discriminator, maybe we need it later
                    torch.save(
                        {
                            "model" : discriminator.state_dict(),
                            "optimizer" : optimizer_d.state_dict()
                        },
                        os.path.join(
                            train_config["path"]["ckpt_path"],
                            f"discriminator_{step}.pth.tar"
                        )
                    )

                if step == total_step:
                    quit()
                step += 1
                outer_bar.update(1)

            inner_bar.update(1)
        epoch += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore_step", type=int, default=0)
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
    # python train.py -p config/preprocess.yaml -m config/model.yaml -t config/train.yaml
