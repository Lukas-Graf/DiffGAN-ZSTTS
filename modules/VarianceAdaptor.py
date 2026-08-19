"""
Hold the VarianceAdaptor for DiffGAN-ZSTTS.
Most of the code is from FastSpeech2:
    - https://github.com/ming024/FastSpeech2/blob/master/model/modules.py

File is written in PyLint
@author: Lukas Graf
"""
import os
import json
from collections import OrderedDict

import numpy as np
import torch
from torch import nn

from modules.helper import Conv1dAutoTranspose
from utils.tools import pad, get_mask_from_lengths


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class VarianceAdaptor(nn.Module):
    """
    The variance adaptor aims to add variance information (e.g., duration, pitch,
    energy, etc.) to the phoneme hidden sequence, which can provide enough information
    to predict variant speech for the one-to-many mapping problem in TTS

    Attributes:
        preprocess_config (dict): Config with all preprocessing infos
        model_config (dict): Config with all model infos
    """
    def __init__(self, preprocess_config: dict, model_config: dict) -> None:
        super().__init__()
        # Initialization of models
        self.duration_predictor = VariancePredictor(model_config)
        self.length_regulator = LengthRegulator()
        self.pitch_predictor = VariancePredictor(model_config)
        self.energy_predictor = VariancePredictor(model_config)

        # Get params from config
        self.pitch_feature_level = preprocess_config["preprocessing"]["pitch"]["feature"]
        self.energy_feature_level = preprocess_config["preprocessing"]["energy"]["feature"]
        assert self.pitch_feature_level in ["phoneme_level", "frame_level"]
        assert self.energy_feature_level in ["phoneme_level", "frame_level"]

        pitch_quantization = model_config["variance_adaptor"]["pitch_quantization"]
        energy_quantization = model_config["variance_adaptor"]["energy_quantization"]
        n_bins = model_config["variance_adaptor"]["n_bins"]
        assert pitch_quantization in ["linear", "log"]
        assert energy_quantization in ["linear", "log"]
        with open(
            os.path.join(
                preprocess_config["path"]["preprocessed_path"],
                "stats.json"
            ),
            encoding="utf-8"
        ) as f:
            stats = json.load(f)
            pitch_min, pitch_max = stats["pitch"][:2]
            energy_min, energy_max = stats["energy"][:2]

        if pitch_quantization == "log":
            self.pitch_bins = nn.Parameter(
                torch.exp(
                    torch.linspace(np.log(pitch_min), np.log(pitch_max), n_bins - 1)
                ),
                requires_grad=False,
            )
        else:
            self.pitch_bins = nn.Parameter(
                torch.linspace(pitch_min, pitch_max, n_bins - 1),
                requires_grad=False,
            )
        if energy_quantization == "log":
            self.energy_bins = nn.Parameter(
                torch.exp(
                    torch.linspace(np.log(energy_min), np.log(energy_max), n_bins - 1)
                ),
                requires_grad=False,
            )
        else:
            self.energy_bins = nn.Parameter(
                torch.linspace(energy_min, energy_max, n_bins - 1),
                requires_grad=False,
            )

        self.pitch_embedding = nn.Embedding(
            n_bins, model_config["diffusion_decoder"]["hidden_dim"]
        )
        self.energy_embedding = nn.Embedding(
            n_bins, model_config["diffusion_decoder"]["hidden_dim"]
        )

    def get_pitch_embedding(self, x, target, mask, control):
        """
        Predicts pitch and projects it (or ground truth target) to dense embeddings.

        Parameters:
            x (Tensor): Encoder outputs
            target (Tensor): Ground-truth pitch (Hz/log-Hz) for training
            mask (Tensor): Sequence padding mask, shape
            control (float): Pitch scaling factor for inference control

        Returns:
            tuple[Tensor, Tensor]: predicted_pitch, pitch_embeddings
        """
        prediction = self.pitch_predictor(x, mask)
        if target is not None:
            embedding = self.pitch_embedding(torch.bucketize(target, self.pitch_bins))
        else:
            prediction = prediction * control
            embedding = self.pitch_embedding(
                torch.bucketize(prediction, self.pitch_bins)
            )
        return prediction, embedding

    def get_energy_embedding(self, x, target, mask, control):
        """
        Predicts energy and projects it (or ground truth target) to dense embeddings.

        Parameters:
            x (Tensor): Encoder outputs
            target (Tensor): Ground-truth energy (dB) for training
            mask (Tensor): Sequence padding mask
            control (float): Energy scaling factor for inference control

        Returns:
            tuple[Tensor, Tensor]: predicted_energy, energy_embeddings
        """
        prediction = self.energy_predictor(x, mask)
        if target is not None:
            embedding = self.energy_embedding(torch.bucketize(target, self.energy_bins))
        else:
            prediction = prediction * control
            embedding = self.energy_embedding(
                torch.bucketize(prediction, self.energy_bins)
            )
        return prediction, embedding

    def forward(
        self,
        x,
        src_mask,
        mel_mask=None,
        max_len=None,
        pitch_target=None,
        energy_target=None,
        duration_target=None,
        p_control=1.0,
        e_control=1.0,
        d_control=1.0,
    ):
        """
        Adapts encoder outputs with duration, pitch, and energy embeddings for decoding.

        Parameters:
            x (Tensor): Encoder outputs
            src_mask (Tensor): Phoneme sequence padding mask
            mel_mask (Tensor, optional): Mel-spectrogram sequence padding mask
            max_len (int, optional): Maximum mel-spectrogram frame length in the batch
            pitch_target (Tensor, optional): Ground-truth pitch target for training
            energy_target (Tensor, optional): Ground-truth energy target for training
            duration_target (Tensor, optional): Ground-truth phoneme duration target for training
            p_control (float): Pitch scaling factor for inference control
            e_control (float): Energy scaling factor for inference control
            d_control (float): Duration/speed scaling factor for inference control

        Returns:
            tuple: x, pitch_predictions, energy_predictions,
                log_duration_predictions, duration_mel_lengths, mel_masks
        """
        pitch_prediction, energy_prediction = None, None
        log_duration_prediction = self.duration_predictor(x, src_mask)
        if self.pitch_feature_level == "phoneme_level":
            pitch_prediction, pitch_embedding = self.get_pitch_embedding(
                x, pitch_target, src_mask, p_control
            )
            x = x + pitch_embedding

            energy_prediction, energy_embedding = self.get_energy_embedding(
                x, energy_target, src_mask, e_control
            )
            x = x + energy_embedding

        if duration_target is not None:
            x, mel_len = self.length_regulator(x, duration_target, max_len)
            duration_rounded = duration_target
        else:
            duration_rounded = torch.clamp(
                (torch.round(torch.exp(log_duration_prediction) - 1) * d_control),
                min=0,
            )
            x, mel_len = self.length_regulator(x, duration_rounded, max_len)
            mel_mask = get_mask_from_lengths(mel_len)

        if self.pitch_feature_level == "frame_level":
            pitch_prediction, pitch_embedding = self.get_pitch_embedding(
                x, pitch_target, mel_mask, p_control
            )
            x = x + pitch_embedding

            energy_prediction, energy_embedding = self.get_energy_embedding(
                x, energy_target, mel_mask, e_control
            )
            x = x + energy_embedding

        return (
            x,
            pitch_prediction,
            energy_prediction,
            log_duration_prediction,
            duration_rounded,
            mel_len,
            mel_mask,
        )


class VariancePredictor(nn.Module):
    """
    Duration, Pitch and Energy Predictor Block used in Variance Adaptor
    """
    def __init__(self, model_config):
        super().__init__()

        # Read params from config
        self.input_size = model_config["phoneme_encoder"]["hidden_dim"]
        self.filter_size = model_config["variance_adaptor"]["filter_size"]
        self.kernel = model_config["variance_adaptor"]["kernel_size"]
        self.conv_output_size = self.filter_size
        self.dropout = model_config["variance_adaptor"]["dropout"]

        # Model structure
        self.conv_layer = nn.Sequential(
            OrderedDict(
                [
                    (
                        "conv1d_1",
                        Conv1dAutoTranspose(
                            self.input_size,
                            self.filter_size,
                            kernel_size=self.kernel,
                            padding=(self.kernel - 1) // 2,
                        ),
                    ),
                    ("relu_1", nn.ReLU()),
                    ("layer_norm_1", nn.LayerNorm(self.filter_size)),
                    ("dropout_1", nn.Dropout(self.dropout)),
                    (
                        "conv1d_2",
                        Conv1dAutoTranspose(
                            self.filter_size,
                            self.filter_size,
                            kernel_size=self.kernel,
                            padding=1,
                        ),
                    ),
                    ("relu_2", nn.ReLU()),
                    ("layer_norm_2", nn.LayerNorm(self.filter_size)),
                    ("dropout_2", nn.Dropout(self.dropout)),
                ]
            )
        )

        self.linear_layer = nn.Linear(self.conv_output_size, 1)

    def forward(self, encoder_output, mask):
        """
        Predicts variance values (pitch, energy, or duration) from hidden representations.

        Parameters:
            x (Tensor): Hidden representation from encoder/Conv layers
            mask (Tensor): Sequence padding mask

        Returns:
            Tensor: Predicted variance values per frame/phoneme
        """
        out = self.conv_layer(encoder_output)
        out = self.linear_layer(out)
        out = out.squeeze(-1)

        if mask is not None:
            out = out.masked_fill(mask, 0.0)

        return out


class LengthRegulator(nn.Module):
    """
    Length Regulator
    """
    def __init__(self):
        super().__init__()

    def length_regulate(self, x, duration, max_len):
        """
        Expands sequence representations based on durations and pads them to equal length.

        Parameters:
            x (Tensor): Hidden representations from the encoder
            duration (Tensor): Integer durations (target or rounded predicted) for frame expansion
            max_len (int, optional): Target length to pad sequences to in the batch

        Returns:
            tuple[Tensor, Tensor]: Expanded and padded tensor, mel-spectrogram frame lengths
        """
        output = []
        mel_len = []
        for batch, expand_target in zip(x, duration):
            expanded = self.expand(batch, expand_target)
            output.append(expanded)
            mel_len.append(expanded.shape[0])

        if max_len is not None:
            output = pad(output, max_len)
        else:
            output = pad(output)

        return output, torch.LongTensor(mel_len).to(DEVICE)

    def expand(self, batch, predicted):
        """
        Repeats individual phoneme hidden vectors according to their predicted/target durations.

        Parameters:
            batch (Tensor): Hidden vectors for a single sentence
            predicted (Tensor): Sequence of duration lengths per phoneme

        Returns:
            Tensor: Time-expanded representations for a single sample
        """
        out = []
        for i, vec in enumerate(batch):
            expand_size = predicted[i].item()
            out.append(vec.expand(max(int(expand_size), 0), -1))
        out = torch.cat(out, 0)

        return out

    def forward(self, x, duration, max_len):
        """
        Expands phoneme sequences to align with mel-spectrogram time frames.

        Parameters:
            x (Tensor): Encoder hidden outputs
            duration (Tensor): Integer phoneme durations
            max_len (int, optional): Maximum target frame length in the batch

        Returns:
            tuple[Tensor, Tensor]: Expanded hidden outputs, sequence frame lengths
        """
        output, mel_len = self.length_regulate(x, duration, max_len)
        return output, mel_len
