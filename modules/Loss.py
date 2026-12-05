import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ssim


def get_lsgan_losses_fn():

    def jcu_loss_fn(logit_cond, logit_uncond, label_fn, mask=None):
        cond_loss = F.mse_loss(logit_cond, label_fn(logit_cond), reduction="none" if mask is not None else "mean")
        cond_loss = (cond_loss * mask).sum() / mask.sum() if mask is not None else cond_loss
        uncond_loss = F.mse_loss(logit_uncond, label_fn(logit_uncond), reduction="none" if mask is not None else "mean")
        uncond_loss = (uncond_loss * mask).sum() / mask.sum() if mask is not None else uncond_loss
        return 0.5 * (cond_loss + uncond_loss)

    def d_loss_fn(r_logit_cond, r_logit_uncond, f_logit_cond, f_logit_uncond, mask=None):
        r_loss = jcu_loss_fn(r_logit_cond, r_logit_uncond, torch.ones_like, mask)
        f_loss = jcu_loss_fn(f_logit_cond, f_logit_uncond, torch.zeros_like, mask)
        return r_loss, f_loss

    def g_loss_fn(f_logit_cond, f_logit_uncond, mask=None):
        f_loss = jcu_loss_fn(f_logit_cond, f_logit_uncond, torch.ones_like, mask)
        return f_loss

    return d_loss_fn, g_loss_fn


class Loss(nn.Module):
    """
    Generator loss of DiffGAN-ZSTTS (paper Eq. 11 - 17):
        L_G = L_recon + L_style + L_adv + L_fm
        L_recon = L_mel + L_VR (pitch, energy, log-duration)
        L_style = CE(frame-level phonemes of ref) + CE(speaker of every local encoding)
    The ZSTTS paper uses 1 - SSIM, MSE and weight 1 for every term. The configs default to the
    DiffGAN-TTS training setup instead (see CHANGES.md): L1 mel / pitch / energy, variance weights
    0.1, sentence-duration loss and the adaptive feature matching weight L_recon / L_fm.
    The discriminator loss (Eq. 18) is available via self.d_loss_fn.
    """
    def __init__(self, preprocess_config, model_config):
        super().__init__()
        self.pitch_feature_level = preprocess_config["preprocessing"]["pitch"]["feature"]
        self.energy_feature_level = preprocess_config["preprocessing"]["energy"]["feature"]
        lambdas = model_config["loss_lambda"]
        self.mel_loss_type = lambdas["mel_loss"] # "l1" | "ssim"
        self.variance_loss_fn = {"l1": F.l1_loss, "mse": F.mse_loss}[lambdas["variance_loss"]]
        self.lambda_mel = lambdas["lambda_mel"]
        self.lambda_duration = lambdas["lambda_duration"]
        self.lambda_pitch = lambdas["lambda_pitch"]
        self.lambda_energy = lambdas["lambda_energy"]
        self.lambda_sent_dur = lambdas["lambda_sent_dur"]
        self.lambda_style = lambdas["lambda_style"]
        self.lambda_adv = lambdas["lambda_adv"]
        self.lambda_fm = lambdas["lambda_fm"] # number or "adaptive"

        self.mse_loss = nn.MSELoss()
        self.phn_ce_loss = nn.CrossEntropyLoss(ignore_index=0) # 0 = padding
        self.spk_ce_loss = nn.CrossEntropyLoss()
        self.d_loss_fn, self.g_loss_fn = get_lsgan_losses_fn()

    def forward(self, batch, pred, d_real=None, d_fake=None, validation=False):
        """
        Parameters:
            batch (dict): Batch from Collate_FN (on device)
            pred (dict): Output of the Generator
            d_real / d_fake (tuple): (cond_feats, uncond_feats) of the Discriminator,
                None during warmup -> no adversarial / feature matching loss
            validation (bool): Leave out the speaker classification loss, the validation
                speakers are unseen and not part of the classifier's classes
        """
        src_masks = ~pred["text_masks"]
        mel_masks = ~pred["mel_masks"]

        # Variance reconstruction loss L_VR (Eq. 14)
        p_loss = self.feature_loss(
            pred["p_pred"], batch["p_targets"], self.pitch_feature_level, src_masks, mel_masks
        )
        e_loss = self.feature_loss(
            pred["e_pred"], batch["e_targets"], self.energy_feature_level, src_masks, mel_masks
        )
        d_loss, sent_d_loss = self.duration_loss(pred["log_duration_pred"], batch["d_targets"], src_masks)

        # Mel loss (Eq. 13), predicted_x0 is already denormalized by the generator
        mel_targets = batch["mels"][:, :mel_masks.shape[1], :]
        if self.mel_loss_type == "ssim":
            mel_loss = self.ssim_loss(pred["predicted_x0"], mel_targets, mel_masks)
        else:
            mel_loss = self.l1_mel_loss(pred["predicted_x0"], mel_targets, mel_masks)
        recon_loss = (
            self.lambda_mel * mel_loss
            + self.lambda_duration * (d_loss + self.lambda_sent_dur * sent_d_loss)
            + self.lambda_pitch * p_loss
            + self.lambda_energy * e_loss
        )

        # Style constraint loss L_style (Eq. 15)
        phn_logits = pred["phoneme_logits"]
        phn_loss = self.phn_ce_loss(
            phn_logits.reshape(-1, phn_logits.size(-1)), batch["ref_phonemes"].reshape(-1)
        )
        style_loss = phn_loss
        if not validation:
            local_valid = ~pred["ref_local_masks"]
            spk_targets = batch["speakers"].unsqueeze(1).expand_as(local_valid)
            spk_loss = self.spk_ce_loss(pred["speaker_logits"][local_valid], spk_targets[local_valid])
            style_loss = style_loss + spk_loss

        g_loss = recon_loss + self.lambda_style * style_loss
        adv_loss = fm_loss = torch.zeros_like(g_loss)
        if d_fake is not None:
            (fake_cond, fake_uncond), (real_cond, real_uncond) = d_fake, d_real
            adv_loss = self.g_loss_fn(fake_cond[-1], fake_uncond[-1]) # Eq. 16
            # Feature matching over the hidden discriminator layers (Eq. 17)
            fm_loss = sum(
                F.l1_loss(f, r.detach())
                for f, r in zip(fake_cond[:-1] + fake_uncond[:-1], real_cond[:-1] + real_uncond[:-1])
            )
            # Adaptive weight of DiffGAN-TTS (Yang et al., 2021): keeps L_fm on the scale of L_recon
            lambda_fm = (recon_loss / fm_loss).detach() if self.lambda_fm == "adaptive" else self.lambda_fm
            g_loss = g_loss + self.lambda_adv * adv_loss + lambda_fm * fm_loss

        losses = {
            "g_loss" : g_loss.item(),
            "recon_loss" : recon_loss.item(),
            "mel_loss" : mel_loss.item(),
            "pitch_loss" : p_loss.item(),
            "energy_loss" : e_loss.item(),
            "duration_loss" : d_loss.item(),
            "sent_duration_loss" : sent_d_loss.item(),
            "phoneme_cls_loss" : phn_loss.item(),
        }
        if not validation:
            losses["speaker_cls_loss"] = spk_loss.item()
        losses["adv_loss"] = adv_loss.item()
        losses["fm_loss"] = fm_loss.item() # unweighted
        return g_loss, losses

    def duration_loss(self, log_d_pred, d_targets, src_masks):
        """ MSE on log durations (FastSpeech2) + log sentence duration (DiffGAN-TTS) """
        log_d_targets = torch.log(d_targets.float() + 1)
        d_loss = self.mse_loss(log_d_pred.masked_select(src_masks), log_d_targets.masked_select(src_masks))
        d_pred = (torch.exp(log_d_pred) - 1).clamp(min=0) * src_masks
        sent_d_loss = self.mse_loss(
            torch.log(d_pred.sum(-1) + 1), torch.log((d_targets.float() * src_masks).sum(-1) + 1)
        )
        return d_loss, sent_d_loss

    def l1_mel_loss(self, mel_pred, mel_target, mel_masks):
        """ Masked L1 on [B, T, n_mel] """
        mask = mel_masks.unsqueeze(-1).expand_as(mel_target)
        return F.l1_loss(mel_pred.masked_select(mask), mel_target.masked_select(mask))

    def feature_loss(self, prediction, target, level, src_masks, mel_masks):
        """ L1 / MSE on pitch / energy on phoneme or frame level """
        mask = src_masks if level == "phoneme_level" else mel_masks
        target = target[:, :mask.shape[1]]
        return self.variance_loss_fn(prediction.masked_select(mask), target.masked_select(mask))

    def ssim_loss(self, mel_pred, mel_target, mel_masks):
        """ 1 - SSIM on [B, 1, T, n_mel], padding is set to the same value in both """
        # ponytail: padded frames are identical in pred and target -> SSIM 1 there, which slightly
        # dilutes the loss for batches with much padding. Per-sample masked SSIM if that matters.
        # Padding is filled with the silence floor so the borders look like real silence
        mask = mel_masks.unsqueeze(-1)
        floor = mel_target.min().detach()
        mel_pred = torch.where(mask, mel_pred, floor)
        mel_target = torch.where(mask, mel_target, floor)
        data_range = (mel_target.max() - floor).clamp(min=1.0).item()
        return 1.0 - ssim(mel_pred.unsqueeze(1), mel_target.unsqueeze(1), data_range=data_range)
