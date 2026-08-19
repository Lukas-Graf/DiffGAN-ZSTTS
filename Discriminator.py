"""
The Discriminator class for DiffGAN-ZSTTS
File written in pylint standard

@author: Lukas Graf
"""

import torch
from torch import nn

from modules.helper import Conv1dAutoTranspose


class Discriminator(nn.Module):
    """
    Discriminator class of DiffGAN-ZSTTS. In the GAN-Training, the discriminator
    decides / predicts if a input mel-spectrogram is real (audio -> spectrogram)
    or fake (Generator -> spectrogram)

    Attributes:
        model_config (dict): Config with all model infos
    """
    def __init__(self, model_config, preprocess_config):
        super().__init__()
        #Parameters from Config
        num_scales = model_config["discriminator"]["num_scales"]
        hidden_dim = model_config["discriminator"]["hidden_dim"]
        speaker_dim = model_config["discriminator"]["speaker_dim"]
        n_mel_channels = preprocess_config["preprocessing"]["mel"]["n_mel_channels"]

        # VocGAN creates multiple scales of the discriminator
        # operating on downsampled audio/spectrograms
        self.scales = nn.ModuleList([
            DiscriminatorScale(hidden_dim, speaker_dim, n_mel_channels) for _ in range(num_scales)
        ])

        # Average pooling handles downsampling the spectrogram inputs
        # for the multi-scale stack
        self.pooling = nn.AvgPool1d(kernel_size=4, stride=2, padding=1, count_include_pad=False)

    def forward(self, x_t, x_t_minus_1, t_emb, s_emb):
        """
        Forward method of pytorch module

        Parameters:
            x_t: Noisy spectrogram target distribution
            x_t_minus_1: Real x_{t-1} or Predicted x'_{t-1}
            t_emb: Diffusion step vector
            s_emb: Reference speaker vector

        Returns:
            tuple: Unconditional Output, Conditional Output and the
                    Feature maps
        """
        uncond_outputs = []
        cond_outputs = []
        feature_maps = []

        for scale_layer in self.scales:
            uncond_out, cond_out, feats = scale_layer(
                x_t,
                x_t_minus_1,
                t_emb,
                s_emb
            )

            uncond_outputs.append(uncond_out)
            cond_outputs.append(cond_out)
            feature_maps.append(feats)

            x_t = self.pooling(x_t.transpose(1, 2)).transpose(1, 2)
            x_t_minus_1 = self.pooling(x_t_minus_1.transpose(1, 2)).transpose(1, 2)

        return uncond_outputs, cond_outputs, feature_maps


class DiscriminatorScale(nn.Module):
    """
    Single-scale discriminator for DiffGAN-ZSTTS.
    Evaluates realism of mel-spectrogram pairs (x_t, x_{t-1}) at one resolution scale.
    Outputs unconditional logits, speaker/timestep-conditioned logits, and intermediate 
    feature maps for Feature Matching Loss.

    Args:
        hidden_dim (int): Number of feature channels in convolutional layers.
        speaker_dim (int): Dimension of speaker embedding vector.
    """
    def __init__(self, hidden_dim: int, speaker_dim: int, mel_channels: int):
        super().__init__()

        # Main Conv1D Block for the input tuple (80 + 80 = 160 channels)
        self.conv1d_block = nn.Sequential(
            Conv1dAutoTranspose(2*mel_channels, hidden_dim, kernel_size=5, stride=1, padding=2),
            nn.LeakyReLU(0.2),
            Conv1dAutoTranspose(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            Conv1dAutoTranspose(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2)
        )

        # Unconditional Prediction Block
        self.uncond_block = nn.Sequential(
            Conv1dAutoTranspose(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            Conv1dAutoTranspose(hidden_dim, 1, kernel_size=3, padding=1)
        )

        # Projections to map embedding spaces to hidden_dim for element-wise addition
        self.step_proj = nn.Linear(hidden_dim, hidden_dim)
        self.speaker_proj = nn.Linear(speaker_dim, hidden_dim)

        # Conditional Prediction Block
        self.cond_block = nn.Sequential(
            Conv1dAutoTranspose(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            Conv1dAutoTranspose(hidden_dim, 1, kernel_size=3, padding=1)
        )

    def forward(self, x_t, x_t_minus_1, t_emb, s_emb):
        """
        Forward method of pytorch module

        Parameters:
            x_t: Noisy spectrogram target distribution
            x_t_minus_1: Real x_{t-1} or Predicted x'_{t-1}
            t_emb: Diffusion step vector
            s_emb: Reference speaker vector

        Returns:
            tuple: Unconditional Output, Conditional Output and the
                    Feature maps
        """
        # Samples come in as B, Seq, C
        # Tuple Concatenation along channel dimension -> Shape: B, T, 160
        x_tuple = torch.cat([x_t, x_t_minus_1], dim=2)

        # Pass through main Conv1D features layer-by-layer to save intermediate activations
        feature_maps = []
        feat = x_tuple
        for layer in self.conv1d_block:
            feat = layer(feat)
            feature_maps.append(feat) # Save feature activation for L_fm

        # Path A: Unconditional Logits
        uncond_out = self.uncond_block(feat)

        # B, 1, C i think
        t_space = self.step_proj(t_emb).unsqueeze(1)
        s_space = self.speaker_proj(s_emb).unsqueeze(1)

        # Element-wise addition -> All have B, Seq, Features now
        conditioned_feat = feat + t_space + s_space

        # Pass conditioned features through Cond Block
        cond_out = self.cond_block(conditioned_feat)

        # Return outputs and the list of feature maps
        return uncond_out, cond_out, feature_maps
