"""
Implementation of the SE-Res2FFT block.
Serves as the main strcuture of the Phoneme Encoder

@author: Lukas Graf
"""

import torch
from torch import nn
import numpy as np

from modules.helper import SEBlock, Conv1dAutoTranspose
from preprocessing.text.symbols import symbols


class PhonemeEncoder(nn.Module):
    """
    TBD
    """
    def __init__(self, model_config):
        super().__init__()

        hidden_dim = model_config["phoneme_encoder"]["hidden_dim"]
        num_heads = model_config["phoneme_encoder"]["num_heads"]
        # Paper explicitly sets scale = 8
        scale = model_config["phoneme_encoder"]["scale"]
        num_layers = model_config["phoneme_encoder"]["num_layers"]
        max_seq_len = model_config["max_seq_len"]

        # Phoneme Embedding
        nr_vocab = len(symbols) + 1
        self.word_embedding = nn.Embedding(
            num_embeddings=nr_vocab, embedding_dim=hidden_dim, padding_idx=0
        )

        # Positional Encoding
        self.register_buffer(
            "position_enc",
            get_sinusoid_encoding_table(max_seq_len+1, hidden_dim).unsqueeze(0),
        )

        # 3. Stacked Parallel SE-Res2FFT Blocks
        self.layer_stack = nn.ModuleList(
            [
                SERes2FFTBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    scale=scale
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, texts, src_mask=None):
        """
        TBD
        """
        # texts -> B, seq_length
        _batch_size, seq_len = texts.shape

        # out is now B, Seq, Features
        out = self.word_embedding(texts)
        out = out + self.position_enc[:, :seq_len, :]

        # Is this the right logic?
        residual = out
        for block in self.layer_stack:
            out = block(residual, mask=src_mask)
            residual = out

        return out

# Implementation of the whole SE-Res2FFT block
class SERes2FFTBlock(nn.Module):
    """
    Parallel SE-Res2FFT Block
    - MHSA (Global) and SE-Res2Net (Local) run in PARALLEL on the same input.
    - Fused via addition, followed by LayerNorm and a Conv1D layer.
    """
    def __init__(self, hidden_dim: int, num_heads: int, scale: int = 8):
        super().__init__()
        # Global feature extractor
        self.mhsa = MHSA(hidden_dim=hidden_dim, num_heads=num_heads)

        # Local multi-scale feature extractor
        self.se_res2net = SERes2NetModule(hidden_dim=hidden_dim, scale=scale)

        # Fusion & Post-Processing
        self.norm1 = nn.LayerNorm(hidden_dim)

        # Conv1D following the fused features
        self.conv1 = Conv1dAutoTranspose(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=3,
            padding=1
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x, mask=None):
        """
        TBD
        """
        # x is B, Seq, F
        out_mhsa = self.mhsa(x, mask)
        out_res2 = self.se_res2net(x)

        out_fused = self.norm1(out_mhsa + out_res2)

        # 3. Post-Conv1D Processing (B, T, C -> B, C, T -> B, T, C)
        residual = out_fused
        out_conv = self.conv1(out_fused)

        # Second Residual + Norm
        out = self.norm2(residual + out_conv)

        if mask is not None:
            out = out.masked_fill(mask.unsqueeze(-1), 0)

        return out

# Implementation of SE-Res2Net block
class SERes2NetModule(nn.Module):
    """
    TBD
    """
    def __init__(self, hidden_dim, scale):
        super().__init__()

        self.layer1 = Conv1dBlock(
            in_dim=hidden_dim,
            out_dim=hidden_dim,
            kernel_size=1,
            dilation=1)

        self.layer2 = Res2DilatedLayer(
            in_dim=hidden_dim,
            scale=scale,
            kernel_size=3,
            dilation=2
        )

        self.layer3 = Conv1dBlock(
            in_dim=hidden_dim,
            out_dim=hidden_dim,
            kernel_size=1,
            dilation=1
        )

        self.se_block = SEBlock(hidden_dim=hidden_dim)

    def forward(self, x):
        """
        TBD
        """
        residual = x
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.se_block(out)

        # Element wise
        return out + residual

# Implementation of Res2DilatedLayer
class Res2DilatedLayer(nn.Module):
    """
    TBD
    """
    def __init__(self, in_dim: int, scale: int, kernel_size: int, dilation: int):
        super().__init__()
        self.scale = scale
        self.sub_dim = in_dim // scale

        padding = ((kernel_size-1)*dilation) // 2

        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=self.sub_dim,
                    out_channels=self.sub_dim,
                    kernel_size=kernel_size,
                    padding=padding,
                    dilation=dilation
                ) for _ in range(scale-1)
            ]
        )

        self.bns = nn.ModuleList(
            [nn.BatchNorm1d(num_features=self.sub_dim) for _ in range(scale-1)]
        )

        self.relu = nn.ReLU()

    def forward(self, x):
        """
        TBD
        """
        # Create the features

        splits = torch.split(x, self.sub_dim, dim=2)
        out_splits = []

        out_splits.append(splits[0])
        prev = splits[0]

        # residual loop -> Skip first
        for i in range(1, self.scale):
            current_input = splits[i] + prev

            # Transpose
            conv_in = current_input.transpose(1, 2)
            conv_out = self.convs[i-1](conv_in)
            conv_out = self.bns[i-1](conv_out)
            conv_out = self.relu(conv_out)
            current_output = conv_out.transpose(1, 2)

            out_splits.append(current_output)
            prev = current_output

        return torch.cat(out_splits, dim=2) # B, Seq, Features

#Implementation of MulitHeadSelfAttention (MHSA)
class MHSA(nn.Module):
    """
    TBD
    """
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        # 1. Attention matrix dropout via the `dropout` parameter
        self.mhsa = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # 2. Residual path dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        """
        TBD
        """
        attn_out, _attn_weights = self.mhsa(
            x, x, x, key_padding_mask=key_padding_mask
        )

        # Apply dropout on the output projection before residual addition & norm
        return x + self.dropout(attn_out)

# Implementation of Conv1dBlock
class Conv1dBlock(nn.Module):
    """
    TBD
    """
    def __init__(self, in_dim, out_dim, kernel_size, dilation):
        super().__init__()

        padding = ((kernel_size-1)*dilation) // 2

        # This blokc come sbefore and after Res2 Dilated
        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels=in_dim,
                out_channels=out_dim,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation
            ),
            nn.BatchNorm1d(num_features=out_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        """
        TBD
        """
        # Change dimensions for conv1d
        x = x.transpose(1, 2)
        out = self.block(x)
        # transform back for next block
        return out.transpose(1, 2)

def get_sinusoid_encoding_table(n_position, d_hid, padding_idx=None):
    """ Sinusoid position encoding table """

    def cal_angle(position, hid_idx):
        return position / np.power(10000, 2 * (hid_idx // 2) / d_hid)

    def get_posi_angle_vec(position):
        return [cal_angle(position, hid_j) for hid_j in range(d_hid)]

    sinusoid_table = np.array(
        [get_posi_angle_vec(pos_i) for pos_i in range(n_position)]
    )

    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # dim 2i
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # dim 2i+1

    if padding_idx is not None:
        # zero vector for padding dimension
        sinusoid_table[padding_idx] = 0.0

    return torch.FloatTensor(sinusoid_table)
