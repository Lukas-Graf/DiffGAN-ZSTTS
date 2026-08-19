"""
Implementation of Diffusion Decoder from DiffGAN-ZSTTS

File written in PyLint
@author: Lukas Graf
"""
import math

import torch
from torch import nn

from modules.helper import Conv1dAutoTranspose


class DiffusionDecoder(nn.Module):
    """
    Overall DiffusionDecoder from the model

    Attributes:
        model_config (dict): Config with all model infos 
        preprocess_config (dict): Config with all preprocessing infos
    """
    def __init__(self, model_config: dict, preprocess_config: dict):
        super().__init__()
        # Read from config
        num_blocks = model_config["diffusion_decoder"]["num_blocks"]
        hidden_dim = model_config["diffusion_decoder"]["hidden_dim"]
        cosine_enc_dim = model_config["diffusion_decoder"]["cosine_enc_dim"]
        n_mel_channels = preprocess_config["preprocessing"]["mel"]["n_mel_channels"]

        # Input "t"-> Pos Embedding -> 2x FC+Mish
        self.pos_emb = CosineTimeEncoding(cosine_enc_dim)
        self.fc_mish_t = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), # Not sure about input
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish()
        )

        self.conv_xt = nn.Sequential(
            Conv1dAutoTranspose(n_mel_channels, hidden_dim, kernel_size=1),
            nn.ReLU()
        )
        self.conv_c = Conv1dAutoTranspose(hidden_dim, hidden_dim, kernel_size=1)

        # The stack of N residual blocks
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(num_blocks)])

        self.post_conv1 = Conv1dAutoTranspose(hidden_dim, hidden_dim, kernel_size=1)
        self.relu = nn.ReLU()
        self.post_conv2 = Conv1dAutoTranspose(hidden_dim, n_mel_channels, kernel_size=1)

    def forward(self, x_t, t, c):
        """
        Initiates the forward process of the diffusion decoder

        Parameters:
            x_t (): Noisy spectrogram
            t (): Diffusion step
            c (): Output of Variance Adaptor

        Returns:
            Tensor: Predicted x_0
        """
        # Position embedding
        t_cos = self.pos_emb(t)
        t_emb = self.fc_mish_t(t_cos).unsqueeze(1) # Unsqueeze makes it B, 1, h_dim

        x_t_proc = self.conv_xt(x_t)
        c_proc = self.conv_c(c)

        h = x_t_proc + t_emb + c_proc

        global_skip = 0
        for block in self.blocks:
            h, skip_out = block(h) # residual connection
            global_skip = global_skip + skip_out

        out = self.post_conv1(global_skip)
        out = self.relu(out)
        out = self.post_conv2(out)

        return out

class ResidualBlock(nn.Module):
    """
    Inner Residual Block of the Diffusion Decoder

    Attributes:
        hidden_dim (int): Size of the hidden dimensions / filters
    """
    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.conv_3x3 = Conv1dAutoTranspose(hidden_dim, hidden_dim, kernel_size=3, padding=1)

        self.tanh = nn.Tanh()
        self.sigmoid = nn.Sigmoid()

        self.conv_skip = Conv1dAutoTranspose(hidden_dim, hidden_dim, kernel_size=1)
        self.conv_res  = Conv1dAutoTranspose(hidden_dim, hidden_dim, kernel_size=1)

    def forward(self, x):
        """
        Forward method that pushes x through the layers

        Parameters:
            x (Tensor): Elementwise addition of c, t, x_t at timestep t

        Returns:
            tuple: next_residual and skip_out
        """
        h = self.conv_3x3(x)

        gated = self.tanh(h) * self.sigmoid(h)

        # Skip
        skip_out = self.conv_skip(gated)

        # Next Residual
        next_residual = self.conv_res(gated) + x

        return next_residual, skip_out


# IMplementation of Position Embedding
class CosineTimeEncoding(nn.Module):
    """
    Transforms diffusion steps into diffusion step embeddings

    Attributes:
        embedding_dim (int): Size of the embedding vector 
    """
    def __init__(self, embedding_dim: int = 256):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass. Cosine Time Encoding to get t into a time embedding dimension

        Parameters:
            t (Tensor): Diffusion steps vector

        Returns:
            Tensor: Diffusion step embedding
        """
        # Step 1: Baseline Cosine Time Transformation
        beta_t = torch.cos(0.5 * math.pi * t) # [B]

        # Step 2: High-frequency sinusoidal projection
        half_dim = self.embedding_dim // 2
        emb_scale = math.log(10000) / (half_dim - 1)
        weights = torch.exp(
            torch.arange(half_dim, dtype=torch.float32, device=t.device) * -emb_scale
        )

        scaled_time = beta_t.unsqueeze(1) * weights.unsqueeze(0) # [B, half_dim]
        time_emb = torch.cat(
            [torch.sin(scaled_time), torch.cos(scaled_time)],
            dim=-1
        ) # [B, embedding_dim]

        if self.embedding_dim % 2 == 1:
            time_emb = torch.nn.functional.pad(time_emb, (0, 1))

        return time_emb


class VPSDEForwardDiffusion(nn.Module):
    """
    VPSDE Variance Schedule & Forward Process for DiffGAN-ZSTTS.
    
    Args:
        T (int): Total diffusion steps (e.g., 1, 2, 4, 8).
        beta_min (float): VPSDE minimum beta value (default: 0.1).
        beta_max (float): VPSDE maximum beta value (default: 20.0).
    """
    def __init__(self, model_config):
        super().__init__()
        self.T = model_config["diffusion_decoder"]["T"]
        self.beta_min = model_config["diffusion_decoder"]["beta_min"]
        self.beta_max = model_config["diffusion_decoder"]["beta_max"]

        # 1. Compute discrete timesteps t = 1, 2, ..., T
        # (1-indexed matching the paper's formula)
        t_steps = torch.arange(1, self.T + 1, dtype=torch.float32)

        # 2. Formula (7): VPSDE Beta schedule
        exponent = (self.beta_min * (1.0 / self.T)) - 0.5 * (self.beta_max - self.beta_min) * ((2 * t_steps - 1) / (self.T**2))
        betas = 1.0 - torch.exp(exponent)

        # 3. Standard DDPM closed-form accumulators
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        # Pre-compute square root multipliers for closed-form sampling
        sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

        # Register non-trainable buffers (automatically handles GPU/CPU devices)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", sqrt_alphas_cumprod)
        self.register_buffer("sqrt_one_minus_alphas_cumprod", sqrt_one_minus_alphas_cumprod)

    def q_sample(self, x_0, t, noise=None):
        """
        Closed-form forward process: q(x_t | x_0)
        
        Args:
            x_0 (torch.Tensor): Original clean target
            t (torch.Tensor): Tensor of integer timesteps for batch elements
            noise (torch.Tensor, optional): Gaussian noise
            
        Returns:
            x_t (torch.Tensor): Noisy mel-spectrogram at step t.
            noise (torch.Tensor): The added noise tensor.
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        # Extract parameters corresponding to batch indices t
        sqrt_alpha_bar_t = self._extract(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alpha_bar_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)

        x_t = sqrt_alpha_bar_t * x_0 + sqrt_one_minus_alpha_bar_t * noise
        return x_t, noise

    def _extract(self, a, t, x_shape):
        """Broadcasts 1D tensor values into batch shape for element-wise multiplication."""
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))
