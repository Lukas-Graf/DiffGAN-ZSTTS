"""
The Generator class for DiffGAN-ZSTTS
File written in pylint standard

@author: Lukas Graf
"""
import os
import json

import torch
from torch import nn

from utils.tools import get_mask_from_lengths
from modules.PhonemeEncoder import PhonemeEncoder
from modules.SpeakerEncoder import SpeakerEncoder
from modules.VarianceAdaptor import VarianceAdaptor
from modules.DiffusionDecoder import DiffusionDecoder, VPSDEForwardDiffusion


class Generator(nn.Module):
    """
    Generator class of DiffGAN-ZSTTS. In the GAN-Training, the generator tries to
    convince / trick the Discriminator into thincking that the generated 
    mel-spectrograms are real (not synthezised)

    Attributes:
        preprocess_config (dict): Config with all preprocessing infos
        model_config (dict): Config with all model infos
        is_training (bool): Boolean if the model is in training or inference mode
    """
    def __init__(self, preprocess_config: dict, model_config: dict,
                 is_training: bool =True) -> None:
        super().__init__()
        self.is_training = is_training
        self.n_mel_channels = preprocess_config["preprocessing"]["mel"]["n_mel_channels"]

        # Speaker embedding
        with open(
            os.path.join(
                preprocess_config["path"]["preprocessed_path"], "speakers.json"
            ),
            "r",
            encoding="utf-8"
        ) as f:
            n_speaker = len(json.load(f))

        # Model components
        self.phoneme_encoder = PhonemeEncoder(model_config)
        self.speaker_encoder = SpeakerEncoder(model_config, n_speaker)
        self.variance_adaptor = VarianceAdaptor(preprocess_config, model_config)
        self.decoder = DiffusionDecoder(model_config, preprocess_config)
        self.diffusion_process = VPSDEForwardDiffusion(model_config)

        # Speaker embedding
        self.speaker_emb = nn.Embedding(
            num_embeddings=n_speaker,
            embedding_dim=model_config["phoneme_encoder"]["hidden_dim"]
        )

    def forward(
            self,
            speakers,
            texts,
            texts_lengths,
            max_texts_lenghts,
            mels=None,
            mel_lengths=None,
            max_mel_lengths=None,
            p_targets=None,
            e_targets=None,
            d_targets=None,
            p_control=1.0,
            e_control=1.0,
            d_control=1.0,
        ):
        """
        Forward method of pytorch module (Generator) in this case. All
        parameters are over the whole batch
        The function is called in the forward process.

        Parameters:
            speakers: Speaker ids in the batch
            texts: Phonemes of the spoken text
            texts_lengths: Lengths of each phoneme sequence
            max_texts_lenghts: Max value of the texts lengths
            mels: Audios transformed into mel spectrograms
            mel_lengths: Lengths of all the spectrograms
            max_mel_lengths: Max value of the mel_engths
            p_targets: Pitch target values
            e_targets: Energy traget values
            d_targets: Duration target values
            p_control
            e_control
            d_control
        """
        # Get masks for text and mel padding
        text_masks = get_mask_from_lengths(texts_lengths, max_texts_lenghts)
        mel_masks = (
            get_mask_from_lengths(mel_lengths, max_mel_lengths)
            if mel_lengths is not None
            else None
        )

        # Call encoders -> Speaker and phoneme
        # both texts and text_masks have shape B, dim -> 16, 203
        # out_phon_enc is then B, Seq, Features (h_dim)
        out_phon_enc = self.phoneme_encoder(texts, text_masks)

        # Call Speaker encoder
        # logits are used for training the ds encoders
        # Here mels is B, Seq, Feature where feature is 80;
        # the lengths are 1d tensors [16*int(random_int)]
        style_embed, _alignments, phone_logits, spk_logits = self.speaker_encoder(
            mels,
            out_phon_enc,
            texts_lengths,
            mel_lengths,
            self.is_training
        )

        # print(style_embed.shape) = B, Seq, h_dim
        # print(phone_logits.shape) = B, Seq; h_dim
        # print(spk_logits.shape) = B, Seq

        # Variance adaptor
        if self.speaker_emb is not None:
            spk_embedding = self.speaker_emb(speakers).unsqueeze(1).expand(
                -1, max_texts_lenghts, -1
            )
            # This becomes B, Seq, 256 (Features)
        else:
            spk_embedding = self.speaker_emb

        # This si combined input for VA
        adaptor_input = out_phon_enc + spk_embedding + style_embed
        (
            output_c_va,
            p_pred,
            e_pred,
            log_dur_pred,
            dur_rounded,
            mel_lengths,
            mel_masks
        ) = self.variance_adaptor(
            adaptor_input, text_masks, mel_masks, max_mel_lengths,
            p_targets, e_targets, d_targets,
            p_control, e_control, d_control
        )

        if self.is_training:
            batch_size = texts.size(0)

            # Sample random diffusion steps t in range [0, T-1] for batch
            t = torch.randint(
                0,
                self.diffusion_process.T,
                (batch_size,),
                device=texts.device
            ).long()

            # Ensure target mel x_0 shape is [B, 80, T_mel] -> Why?
            # x_0 = mels.transpose(1, 2) if mels.dim() == 3 and mels.size(2) == self.n_mel_channels else mels

            # Forward VPSDE Process: q(x_t | x_0)
            x_t, _added_noise = self.diffusion_process.q_sample(x_0=mels, t=t)
            # print(x_t.shape) -> B, Seq, win_len (80)
            # print(t.shape) -> B -> 1d vector
            # print(output_c_va.shape) -> B, Seq, Features
            # Diffusion Decoder predicts clean x_0 given (x_t, t, c)
            pred_x0 = self.decoder(x_t=x_t, t=t, c=output_c_va)

            return (
                pred_x0,
                phone_logits,
                spk_logits,
                p_pred,
                e_pred,
                log_dur_pred,
                dur_rounded,
                text_masks,
                mel_masks,
                texts_lengths,
                mel_lengths,
                x_t,
                t,
                self.speaker_emb(speakers)
            )

        # --- Inference Reverse Denoising ---
        batch_size, _, mel_len = output_c_va.shape

        # Start from pure Gaussian noise [B, 80, T_mel]
        x_t = torch.randn(
            batch_size,
            self.n_mel_channels,
            mel_len,
            device=texts.device
        )

        # Iteratively denoise from t = T-1 down to 0
        for step in reversed(range(self.diffusion_process.T)):
            t_tensor = torch.full((batch_size,), step, device=texts.device, dtype=torch.long)
            x_t = self.decoder(x_t=x_t, t=t_tensor, c=output_c_va)

        return x_t, mel_masks


if __name__ == "__main__":
    print("Not implemented yet!")
