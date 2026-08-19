"""
Defines the loss calculation for the model

File is written in PyLint
@author: Lukas Graf
"""

import torch
from torch import nn
import torch.nn.functional as F
from pytorch_msssim import ssim # SSIM loss

class Loss(nn.Module):
    """
    TBD
    """
    def __init__(self, preprocess_config) -> None:
        super().__init__()
        self.pitch_feature_level = preprocess_config["preprocessing"]["pitch"]["feature"]
        self.energy_feature_level = preprocess_config["preprocessing"]["energy"]["feature"]

        # Define loss functions
        self.mse_loss = nn.MSELoss()
        self.cross_entropy_cnt = nn.CrossEntropyLoss(ignore_index=0)
        self.cross_entropy_spk = nn.CrossEntropyLoss()

    def forward(self, inputs, predictions_gen, predictions_disc_real,
                predictions_disc_fake):
        """
        TBD
        """
        # Ground Truth from dataset
        # texts variable from input is also padded
        (
            speakers,
            texts,
            _texts_lengths,
            _max_text_lengths,
            mel_targets,
            _mel_lengths,
            _max_mel_lengths,
            pitch_targets,
            energy_targets,
            duration_targets,
        ) = inputs[2:]

        # Predictions from generator
        (
            mel_pred,
            phone_logits,
            spk_logits,
            p_pred,
            e_pred,
            log_dur_pred,
            _dur_rounded,
            text_masks,
            mel_masks,
            _texts_lengths,
            _mel_lengths,
            *_
        ) = predictions_gen

        # Predictions from discriminator
        real_uncond, real_cond, real_feature = predictions_disc_real
        fake_uncond, fake_cond, fake_feature = predictions_disc_fake

        # Postprocessing with masks
        text_masks = ~text_masks
        mel_masks = ~mel_masks
        log_duration_targets = torch.log(duration_targets.float() + 1)
        mel_targets = mel_targets[:, : mel_masks.shape[1], :]
        mel_masks = mel_masks[:, :mel_masks.shape[1]]

        log_duration_targets.requires_grad = False
        pitch_targets.requires_grad = False
        energy_targets.requires_grad = False
        mel_targets.requires_grad = False

        # I am not quite sure if the other modules only support frame or both level
        if self.pitch_feature_level == "phoneme_level":
            p_pred = p_pred.masked_select(text_masks)
            pitch_targets = pitch_targets.masked_select(text_masks)
        elif self.pitch_feature_level == "frame_level":
            p_pred = p_pred.masked_select(mel_masks)
            pitch_targets = pitch_targets.masked_select(mel_masks)

        if self.energy_feature_level == "phoneme_level":
            e_pred = e_pred.masked_select(text_masks)
            energy_targets = energy_targets.masked_select(text_masks)
        if self.energy_feature_level == "frame_level":
            e_pred = e_pred.masked_select(mel_masks)
            energy_targets = energy_targets.masked_select(mel_masks)

        log_dur_pred = log_dur_pred.masked_select(text_masks)
        log_duration_targets = log_duration_targets.masked_select(text_masks)

        # Variance Adaptor Loss -> L_VR
        pitch_loss = self.mse_loss(p_pred, pitch_targets)
        energy_loss = self.mse_loss(e_pred, energy_targets)
        duration_loss = self.mse_loss(log_dur_pred, log_duration_targets)
        L_VR = pitch_loss + energy_loss + duration_loss

        # Reconstruction Loss of Mel-Spectrogram -> L_recon
        mask = mel_masks.unsqueeze(-1)  # [B, T, 1]
        mel_pred_masked = mel_pred * mask
        mel_targets_masked = mel_targets * mask
        # 4d for SSIM
        mel_pred_ssim = mel_pred_masked.unsqueeze(1)    # [B, 1, T, 80]
        mel_targets_ssim = mel_targets_masked.unsqueeze(1) # [B, 1, T, 80]
        #dynamic data range
        data_range = (mel_targets.max() - mel_targets.min()).clamp(min=1.0).item()
        L_mel = 1.0 - ssim(X=mel_pred_ssim, Y=mel_targets_ssim, data_range=data_range)
        L_recon = L_mel + L_VR

        # Loss from classifiers in CDFSE module -> L_style
        phone_targets_down = self.calc_phone_targets(
            texts=texts,
            duration_targets=duration_targets,
            phone_logits_size=phone_logits.size(1)
        )
        L_cont = self.cross_entropy_cnt(
            phone_logits.view(-1, phone_logits.size(-1)),
            phone_targets_down.view(-1)
        )
        L_speaker = self.cross_entropy_spk(spk_logits, speakers)
        L_style = L_cont + L_speaker

        # Adverserial Loss -> L_adv
        L_adv = self.compute_generator_adv_loss(fake_uncond, fake_cond)

        # Feature matching loss L_fm
        L_fm = self.compute_feature_matching_loss(real_feature, fake_feature)

        # Total generator loss -> L_G
        L_G = L_recon + L_style + L_adv + L_fm

        # Discriminator Loss
        L_D = self.compute_discriminator_loss(
            real_uncond, real_cond, fake_uncond, fake_cond
        )

        return L_G, L_D, {
            "L_G": L_G.item(),
            "L_D": L_D.item(),
            "L_pitch": pitch_loss.item(),
            "L_energy": energy_loss.item(),
            "L_duration": duration_loss.item(),
            "L_VR": L_VR.item(),
            "L_mel": L_mel.item(),
            "L_cont": L_cont.item(),
            "L_spk": L_speaker.item(),
            "L_style": L_style.item(),
            "L_adv": L_adv.item(),
            "L_fm": L_fm.item(),
        }

    def calc_phone_targets(self, texts, duration_targets, phone_logits_size):
        """
        TBD
        """
        # Check that texts and duration_targets are of same size
        assert texts.shape == duration_targets.shape, \
            "Shape miswatch in 'calc_phone_targets'!"
        batch_frame_targets = []
        for i in range(texts.size(0)):
            # Repeat each phoneme ID by its duration count for this sample
            frame_seq = torch.repeat_interleave(texts[i], duration_targets[i].long())
            batch_frame_targets.append(frame_seq)

        # Pad to batch max length -> [B, T_mel]
        phone_targets = torch.nn.utils.rnn.pad_sequence(
            batch_frame_targets, batch_first=True, padding_value=0
        )

        phone_targets_down = F.interpolate(
            phone_targets.unsqueeze(1).float(),
            size=phone_logits_size,
            mode="nearest"
        ).squeeze(1).long()

        return phone_targets_down

    def compute_generator_adv_loss(self, fake_uncond_outputs, fake_cond_outputs):
        """
        TBD
        """
        L_adv = 0.0
        num_heads = 0
        for uncond_score, cond_score in zip(fake_uncond_outputs, fake_cond_outputs):
            loss_uncond = F.mse_loss(uncond_score, torch.ones_like(uncond_score))
            loss_cond = F.mse_loss(cond_score, torch.ones_like(cond_score))
            L_adv += (loss_uncond + loss_cond)
            num_heads += 2
        return L_adv / num_heads

    def compute_discriminator_loss(self, real_uncond_outputs, real_cond_outputs, 
                                   fake_uncond_outputs, fake_cond_outputs):
        """
        TBD
        """
        L_D = 0.0
        num_heads = 0
        for real_u, real_c, fake_u, fake_c in zip(
            real_uncond_outputs, real_cond_outputs, fake_uncond_outputs, fake_cond_outputs
        ):
            loss_real_u = F.mse_loss(real_u, torch.ones_like(real_u))
            loss_real_c = F.mse_loss(real_c, torch.ones_like(real_c))
            loss_fake_u = F.mse_loss(fake_u, torch.zeros_like(fake_u))
            loss_fake_c = F.mse_loss(fake_c, torch.zeros_like(fake_c))

            L_D += (loss_real_u + loss_real_c + loss_fake_u + loss_fake_c)
            num_heads += 4
        return L_D / num_heads

    def compute_feature_matching_loss(self, real_features, fake_features):
        """
        Computes Feature Matching Loss: sum of L1 distances across
        intermediate layer activations
        """
        L_fm = 0.0
        num_layers = 0

        # Iterate over scales
        for real_feats, fake_feats in zip(real_features, fake_features):
            # Iterate over conv layers within scale
            for real_f, fake_f in zip(real_feats, fake_feats):
                # L1 norm between real and fake activations (detach real to avoid G updating R)
                L_fm += F.l1_loss(fake_f, real_f.detach())
                num_layers += 1

        return L_fm / num_layers
