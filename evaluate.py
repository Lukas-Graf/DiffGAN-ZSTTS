"""
Evaluation script for the validation set

@author: Lukas Graf
"""
import torch
from torch import nn
from torch.utils.data import DataLoader

from utils.tools import to_device, log
from data.DataPipeline import LibriTTSDataset


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate(models, step, configs, val_logger, vocoder=None):
    """
    Evaluates the Generator and Discriminator on the validation dataset.
    
    Parameters:
        models (tuple): (generator, discriminator, loss_fn)
        step (int): Current global step
        configs (tuple): (preprocess_config, model_config, train_config)
        val_logger (SummaryWriter): Tensorboard logger for validation
        vocoder (optional): Pretrained vocoder to render audio from mels
        
    Returns:
        str: Formatted evaluation message for logging
    """
    generator, discriminator, loss_fn = models
    preprocess_config, _model_config, train_config = configs

    generator.eval()
    discriminator.eval()

    val_dataset = LibriTTSDataset(
        "val.txt", preprocess_config, train_config,
        sort=False, drop_last=False
    )
    batch_size = train_config["dataset"]["batch_size"]
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=val_dataset.collate_fn,
    )

    loss_means = {}
    total_samples = 0
    with torch.no_grad():
        for batchs in val_loader:
            for batch in batchs:
                batch = to_device(batch, DEVICE)
                speakers = batch[2]
                mels = batch[6]

                # Gen forward
                predictions_gen = generator(*(batch[2:]))
                pred_x0 = predictions_gen[0]
                x_t = predictions_gen[11]
                t = predictions_gen[12]

                # Speaker , Timestep Embeddings
                t_emb = generator.decoder.pos_emb(t)
                s_emb = generator.speaker_emb(speakers)

                # Real & Fake x_{t-1}
                t_minus_1 = torch.clamp(t - 1, min=0)
                real_x_t_minus_1, _ = generator.diffusion_process.q_sample(x_0=mels, t=t_minus_1)
                fake_x_t_minus_1, _ = generator.diffusion_process.q_sample(x_0=pred_x0, t=t_minus_1)

                # Disc forward
                predictions_disc_real = discriminator(x_t, real_x_t_minus_1, t_emb, s_emb)
                predictions_disc_fake = discriminator(x_t, fake_x_t_minus_1, t_emb, s_emb)

                _loss_g, _loss_d, loss_dict = loss_fn(
                    inputs=batch,
                    predictions_gen=predictions_gen,
                    predictions_disc_real=predictions_disc_real,
                    predictions_disc_fake=predictions_disc_fake,
                )

                # Accumulate weighted losses for accurate dataset average
                current_batch_size = mels.size(0)
                total_samples += current_batch_size
                for key, val in loss_dict.items():
                    if key not in loss_means:
                        loss_means[key] = 0.0
                    loss_means[key] += val.item() * current_batch_size

        # Average losses over dataset size
        for key in loss_means:
            loss_means[key] /= total_samples

        losses_list = list(loss_means.values())
        log(val_logger, step, losses=losses_list)

    generator.train()
    discriminator.train()

    message = (
        f"Validation Step {step} | "
        f"G Loss: {loss_means.get('loss_g', 0):.4f} | "
        f"D Loss: {loss_means.get('loss_d', 0):.4f} | "
        f"Mel Loss: {loss_means.get('mel_loss', 0):.4f}"
    )
    return message
