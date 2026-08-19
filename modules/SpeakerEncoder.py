"""
Implementation of the Multi head speaker encoder class
Th class uses CDFSE from an Interspeech paper from 2022

@author: Lukas Graf
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

from preprocessing.text.symbols import symbols
from modules.helper import Conv1dAutoTranspose, SEBlock
from utils.tools import get_mask_from_lengths


class SpeakerEncoder(nn.Module):
    """
    TBD
    """
    def __init__(self, model_config, num_speakers):
        super().__init__()

        # Read params from config
        in_size = model_config["speaker_encoder"]["in_dim"]
        hidden_dim = model_config["speaker_encoder"]["hidden_dim"]
        h_dim_classifiers = model_config["speaker_encoder"]["dim_classifiers"]

        self.prenet = PreNet(in_size=in_size)
        self.mel_content_enc = MelContentEncoder()

        # Downsample Encoder
        self.ds_spk_enc = DownsampleEncoder(in_size=hidden_dim)
        self.ds_cont_enc = DownsampleEncoder(in_size=hidden_dim)

        # Classifier
        self.phon_clf = PhonemeClassifier(
            hidden_dim=h_dim_classifiers, num_phonemes=len(symbols)+1
            )
        self.spk_clf = SpeakerClassifier(
            hidden_dim=h_dim_classifiers, num_speakers=num_speakers
        )

        # Reference Attention
        self.ref_att = ReferenceAttention()

        self.se_block = SEBlock(
            model_config["speaker_encoder"]["se_block_out"]
        )

    def forward(self, ref_mel, text_embeddings, text_lengths=None,
                ref_mel_lengths=None, is_training=True):
        """
        TBD
        """
        # No transpose because prenet uses Conv1dAutoTranspose
        # Features is the hidden_dim here
        x_prenet = self.prenet(ref_mel) # [B, Seq, Features (512)]

        # Feature Extraction
        content_feats = self.mel_content_enc(x_prenet)
        content_keys = self.ds_cont_enc(content_feats)
        speaker_values = self.ds_spk_enc(x_prenet)

        # --- Multi-Reference Attention ---
        style_embed, _alignments = self.ref_att(
            text_embeddings=text_embeddings,
            text_lengths=text_lengths,
            key=content_keys,
            value=speaker_values,
            ref_mels=ref_mel,
            ref_mel_lengths=ref_mel_lengths
        )

        # The output of reference attention is the same and should be the same
        # -> Batch, Seq, Feat (256 here i think)
        # Check if dimension in reference attention are right 256 and 128
        # Get final style embedding for variance adaptor
        style_embed = self.se_block(style_embed)

        # Phoneme and Speaker classifiers
        phone_logits, spk_logits = None, None
        if is_training:
            # Here we have Batch, Seq, Features
            phone_logits = self.phon_clf(content_keys)
            spk_logits = self.spk_clf(speaker_values)

        return style_embed, _alignments, phone_logits, spk_logits


class PreNet(nn.Module):
    """
    TBD
    """
    def __init__(self, in_size: int, hidden_size: int =512,
                 kernel_size: int =5, padding: int =2) -> None:
        super().__init__()
        self.block = nn.Sequential(
            Conv1dAutoTranspose(
                in_channels=in_size,
                out_channels=hidden_size,
                kernel_size=kernel_size,
                padding=padding
            ),
            nn.ReLU(),
            Conv1dAutoTranspose(
                in_channels=hidden_size,
                out_channels=hidden_size,
                kernel_size=kernel_size,
                padding=padding
            ),
            nn.ReLU()
        )

    def forward(self, x):
        """
        TBD
        """
        return self.block(x)


class MelContentEncoder(nn.Module):
    """
    TBD
    """
    def __init__(self, d_model: int =512, nhead: int =8,
                 num_lay: int =4):
        super().__init__()
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            batch_first=True
        )
        self.transformer_blocks = nn.TransformerEncoder(
            encoder_layer=encoder_layers,
            num_layers=num_lay
        )

    def forward(self, x):
        """
        TBD
        """
        return self.transformer_blocks(x)


class PhonemeClassifier(nn.Module):
    """
    Predicts the frame-level phoneme labels from the
    outputs of the mel content encoder, to constrain it to
    encode content information

    I think this is only used for training
    """
    def __init__(self, hidden_dim, num_phonemes):
        super().__init__()
        self.projection = nn.Linear(hidden_dim, num_phonemes)

    def forward(self, content_embeddings):
        """
        TBD
        """
        logits = self.projection(content_embeddings)
        return logits


class SpeakerClassifier(nn.Module):
    """
    TBD
    """
    def __init__(self, hidden_dim, num_speakers):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(), # Or nn.Mish()
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_speakers)
        )

    def forward(self, local_speaker_embeddings):
        """
        TBD
        """
        # Dim 1 to pool across time/seq dimension -> B,T,F so 1
        pooled = torch.mean(local_speaker_embeddings, dim=1)
        logits = self.classifier(pooled)
        return logits


class DownsampleEncoder(nn.Module):
    """
    TBD
    """
    def __init__(self, in_size: int, kernel_size: int =3):
        super().__init__()
        filter_sizes: list[int] = [128, 256, 512, 512]
        layers = []

        current_in: int = in_size
        for out_size in filter_sizes:
            layers.extend(
                [
                    nn.Conv1d(
                        in_channels=current_in,
                        out_channels=out_size,
                        kernel_size=kernel_size,
                        padding=1
                    ),
                    nn.AvgPool1d(kernel_size=2),
                    nn.ReLU(),
                    nn.BatchNorm1d(num_features=out_size)
                ]
            )
            current_in = out_size

        self.conv_block = nn.Sequential(*layers)
        self.fc = nn.Sequential(
            nn.Linear(in_features=current_in, out_features=256),
            nn.Tanh()
        )

    def forward(self, x):
        """
        TBD
        """
        # Transpose is needed here bec B, Seq, Features comes in and 1dconv is used
        x = x.transpose(1, 2)
        out = self.conv_block(x)
        out = out.transpose(1, 2)
        out = self.fc(out)
        return out


class ReferenceAttention(nn.Module):
    """
    TBD
    """
    def __init__(self, query_dim=256, key_dim=256,
                 ref_attention_dim=128, ref_attention_dropout=0):
        super(ReferenceAttention, self).__init__()
        self.attn = ScaledDotProductAttention(
            query_dim,
            key_dim,
            ref_attention_dim,
            ref_attention_dropout
            )

    def forward(self, text_embeddings, text_lengths, key,
                value, ref_mels, ref_mel_lengths):
        """
        TBD
        """
        if text_lengths is None and ref_mel_lengths is None:
            attn_mask = None
        else:
            # Get attention mask
            # 1. text mask
            text_total_length = text_embeddings.size(1)  # [N, T_x, dim]
            text_mask = get_mask_from_lengths(
                text_lengths,
                text_total_length
                ).float().unsqueeze(-1)  # [B, seq_len, 1]
            # 2. mel mask (regularized to phoneme_scale)
            ref_mel_total_length = ref_mels.size(1)  # [N, T_y, n_mels]
            ref_mel_mask = get_mask_from_lengths(
                ref_mel_lengths,
                ref_mel_total_length
                ).float().unsqueeze(-1)  # [B, rseq_len, 1]
            ref_mel_mask = F.interpolate(
                ref_mel_mask.transpose(1, 2),
                size=key.size(1)
                )  # [B, 1, Ty]

            # 3. The attention mask
            attn_mask = 1 - torch.bmm(text_mask, ref_mel_mask)  # [N, seq_len, ref_len]

        # Attention
        style_embed, alignments = self.attn(text_embeddings, key, value, attn_mask)

        return style_embed, alignments


class ScaledDotProductAttention(nn.Module):
    """
    From attention is all you need
    """

    def __init__(self, query_dim, key_dim, ref_attention_dim, ref_attention_dropout):
        super().__init__()
        self.dropout = nn.Dropout(ref_attention_dropout) if ref_attention_dropout > 0 else nn.Identity()

        self.d_q = query_dim
        self.d_k = key_dim

        self.linears = nn.ModuleList([
            LinearNorm(in_dim, ref_attention_dim, bias=False, w_init_gain='tanh') \
            for in_dim in (self.d_q, self.d_k)
        ])

        self.score_mask_value = -1e9

    def forward(self, q, k, v, mask=None):
        """
        TBD
        """
        q, k = [linear(vector) for linear, vector in zip(self.linears, (q, k))]
        # alignment = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        alignment = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))

        if mask is not None:
            # Changed mask == 1 to mask == 0
            alignment = alignment.masked_fill_(mask == 1, self.score_mask_value)

        attention_weights = F.softmax(alignment, dim=-1)
        attention_weights = self.dropout(attention_weights) \
            if self.dropout is not None else attention_weights

        attention_context = torch.bmm(attention_weights, v)  # [N, seq_len, prosody_embedding_dim]

        return attention_context, attention_weights

class LinearNorm(torch.nn.Module):
    """
    TBD
    """
    def __init__(self, in_dim, out_dim, bias=True, w_init_gain='linear'):
        super().__init__()
        self.linear_layer = nn.Linear(in_dim, out_dim, bias=bias)

        nn.init.xavier_uniform_(
            self.linear_layer.weight,
            gain=nn.init.calculate_gain(w_init_gain))

    def forward(self, x):
        """
        TBD
        """
        return self.linear_layer(x)
