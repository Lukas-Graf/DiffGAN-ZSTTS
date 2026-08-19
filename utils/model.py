"""
TBD
"""
import torch

from Generator import Generator
from Discriminator import Discriminator


def get_models(p_config, m_config, t_config, device,
               restore_step: None, is_training: bool =True) -> tuple:
    # if want to load model
    generator = Generator(p_config, m_config, is_training=is_training).to(device)
    discriminator = Discriminator(m_config, p_config).to(device)
    if restore_step:
        gen_ckpt_path = os.path.join(
            train_config["path"]["ckpt_path"],
            f"generator_{restore_step}.pth.tar",
        )
        gen_ckpt = torch.load(gen_ckpt_path)
        generator.load_state_dict(gen_ckpt["model"])

        disc_ckpt_path = os.path.join(
            train_config["path"]["ckpt_path"],
            f"discriminator_{restore_step}.pth.tar",
        )
        disc_ckpt = torch.load(disc_ckpt_path)
        discriminator.load_state_dict(disc_ckpt["model"])

    if is_training:
        optimizer_g = torch.optim.AdamW(
            generator.parameters(),
            lr=t_config["optimizer_generator"]["lr"],
            betas=tuple(t_config["optimizer_generator"]["betas"]),
            eps=t_config["optimizer_generator"]["eps"],
            weight_decay=t_config["optimizer_generator"]["weight_decay"]
        )

        optimizer_d = torch.optim.AdamW(
            discriminator.parameters(),
            lr=t_config["optimizer_discriminator"]["lr"],
            betas=tuple(t_config["optimizer_discriminator"]["betas"]),
            eps=t_config["optimizer_discriminator"]["eps"],
            weight_decay=t_config["optimizer_discriminator"]["weight_decay"]
        )

        if restore_step:
            optimizer_g.load_state_dict(gen_ckpt["optimizer"])
            optimizer_d.load_state_dict(disc_ckpt["optimizer"])

        generator.train()
        discriminator.train()
        return generator, discriminator, optimizer_g, optimizer_d

    generator.eval()
    generator.requires_grad_ = False
    discriminator.eval()
    discriminator.requires_grad_ = False
    return generator, discriminator