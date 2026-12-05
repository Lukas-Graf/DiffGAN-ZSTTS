"""
The Generator class for DiffGAN-ZSTTS
File written in pylint standard

@author: Lukas Graf
"""
import torch
from torch import nn
import torch.nn.functional as F

from utils.tools import get_mask_from_lengths, get_nr_speakers
from modules.PhonemeEncoder import Encoder
from modules.SpeakerEncoder import SpeakerEncoder
from modules.VarianceAdaptor import VarianceAdaptor
from modules.GaussianDiffusion import GaussianDiffusion
from utils.blocks import LinearNorm, ConvNorm, Mish, DiffusionEmbedding


class Generator(nn.Module):
    """
    Generator class of DiffGAN-ZSTTS. In the GAN-Training, the generator tries to
    convince / trick the Discriminator into thincking that the generated 
    mel-spectrograms are real (not synthezised)

    Attributes:
        preprocess_config (dict): Config with all preprocessing infos
        model_config (dict): Config with all model infos
        is_training (bool): Boolean if the model is in training or inference mode

    Goal:
        The model gets text and mel from speaker A, and a ref_mel from speaker A that
        differs from teh original text. The model now has to disentangle the text and
        audio because the text in the reference audio which the speaker encoder and variance
        adaptor sees is different from the original mel.
    """
    def __init__(self, model_config: dict, preprocess_config: dict, train_config: dict) -> None:
        super().__init__()
        self.n_mel_channels = preprocess_config["preprocessing"]["mel"]["n_mel_channels"]

        # Model components
        self.encoder = Encoder(model_config, preprocess_config)
        self.speaker_encoder = SpeakerEncoder(model_config, preprocess_config)
        self.variance_adaptor = VarianceAdaptor(preprocess_config, model_config)
        self.diffusion = GaussianDiffusion(
            "naive", preprocess_config, model_config, train_config
        )

    def forward(
            self,
            texts,
            texts_lengths,
            max_texts_length,
            ref_mels=None,
            ref_mel_lens=None,
            mels=None,
            mel_lengths=None,
            max_mel_length=None,
            p_targets=None,
            e_targets=None,
            d_targets=None,
            p_control=1.0,
            e_control=1.0,
            d_control=1.0,
        ):
        # Get masks for text and mel padding
        # This maps real numbers as False and paddings as True
        text_masks = get_mask_from_lengths(texts_lengths, max_texts_length)
        mel_masks = (
            get_mask_from_lengths(mel_lengths, max_mel_length)
            if mel_lengths is not None
            else None
        )
        max_ref_mel_lens = ref_mels.shape[1]
        ref_mel_masks = get_mask_from_lengths(ref_mel_lens, max_ref_mel_lens)

        # Phoneme Encoder
        phoneme_encoding = self.encoder(texts, text_masks)

        # Multi-Head Speaker Encoder -> phoneme-level speaker embedding
        spk_out = self.speaker_encoder(
            ref_mels, phoneme_encoding, texts_lengths, ref_mel_masks, ref_mel_lens, max_ref_mel_lens
        )

        # Variance Adaptor
        va_input = phoneme_encoding + spk_out["local_speaker_emb"]
        (
            c_emb,
            p_pred,
            e_pred,
            log_dur_pred,
            dur_rounded,
            mel_lengths,
            mel_masks
        ) = self.variance_adaptor(
            va_input, text_masks, mel_masks, max_mel_length,
            p_targets, e_targets, d_targets,
            p_control, e_control, d_control
        )

        # Naive diffusion from DiffGAN-TTS
        (
            x0_pred,
            x_ts,
            x_t_prevs,
            x_t_prev_preds,
            diffusion_step,
        ) = self.diffusion(
            mels, # Diffusion needs the original mels (None -> sampling)
            c_emb,
            None, # Paper Fig. 4: decoder gets no speaker input, speaker info is in c_emb
            mel_masks,
        )
        if mels is not None:
            # In training the diffusion returns normalized mels -> same scale as in inference
            x0_pred = self.diffusion.denorm_spec(x0_pred) * ~mel_masks.unsqueeze(-1)

        return {
            "predicted_x0" : x0_pred,
            "x_ts" : x_ts,
            "x_t_prevs" : x_t_prevs,
            "x_t_prev_preds" : x_t_prev_preds,
            "diffusion_step" : diffusion_step,
            "phoneme_logits" : spk_out["ref_mel_content_pred"],
            "speaker_logits" : spk_out["speaker_predict"],
            "ref_local_masks" : spk_out["ref_local_masks"],
            "ref_alignments" : spk_out["ref_mel_alignments"],
            "p_pred" : p_pred,
            "e_pred" : e_pred,
            "log_duration_pred" : log_dur_pred,
            "dur_rounded" : dur_rounded,
            "text_masks" : text_masks,
            "mel_masks" : mel_masks,
            "ref_mel_masks" : ref_mel_masks,
            "texts_lengths" : texts_lengths,
            "mel_lengths" : mel_lengths,
            "ref_mel_lengths" : ref_mel_lens,
        }

class Discriminator(nn.Module):
    """ JCU Discriminator, conditioned on diffusion step t and speaker label s """

    def __init__(self, preprocess_config, model_config, train_config):
        super().__init__()

        n_mel_channels = preprocess_config["preprocessing"]["mel"]["n_mel_channels"]
        residual_channels = model_config["denoiser"]["residual_channels"]
        n_layer = model_config["discriminator"]["n_layer"]
        n_uncond_layer = model_config["discriminator"]["n_uncond_layer"]
        n_cond_layer = model_config["discriminator"]["n_cond_layer"]
        n_channels = model_config["discriminator"]["n_channels"]
        kernel_sizes = model_config["discriminator"]["kernel_sizes"]
        strides = model_config["discriminator"]["strides"]
        self.multi_speaker = model_config["multi_speaker"]

        self.input_projection = LinearNorm(2 * n_mel_channels, 2 * n_mel_channels)
        self.diffusion_embedding = DiffusionEmbedding(residual_channels)
        self.mlp = nn.Sequential(
            LinearNorm(residual_channels, residual_channels * 4),
            Mish(),
            LinearNorm(residual_channels * 4, n_channels[n_layer-1]),
        )
        if self.multi_speaker:
            self.speaker_emb = nn.Embedding(get_nr_speakers(model_config), residual_channels)
            self.spk_mlp = nn.Sequential(
                LinearNorm(residual_channels, n_channels[n_layer-1]),
            )
        self.conv_block = nn.ModuleList(
            [
                ConvNorm(
                    n_channels[i-1] if i != 0 else 2 * n_mel_channels,
                    n_channels[i],
                    kernel_size=kernel_sizes[i],
                    stride=strides[i],
                    dilation=1,
                )
                for i in range(n_layer)
            ]
        )
        self.uncond_conv_block = nn.ModuleList(
            [
                ConvNorm(
                    n_channels[i-1],
                    n_channels[i],
                    kernel_size=kernel_sizes[i],
                    stride=strides[i],
                    dilation=1,
                )
                for i in range(n_layer, n_layer + n_uncond_layer)
            ]
        )
        self.cond_conv_block = nn.ModuleList(
            [
                ConvNorm(
                    n_channels[i-1],
                    n_channels[i],
                    kernel_size=kernel_sizes[i],
                    stride=strides[i],
                    dilation=1,
                )
                for i in range(n_layer, n_layer + n_cond_layer)
            ]
        )
        self.apply(self.weights_init)

    def weights_init(self, m):
        classname = m.__class__.__name__
        if classname.find("ConvNorm") != -1:
            m.conv.weight.data.normal_(0.0, 0.02)

    def forward(self, x_ts, x_t_prevs, s, t):
        """
        x_ts -- [B, T, H]
        x_t_prevs -- [B, T, H]
        s -- [B] speaker ids
        t -- [B]
        """
        x = self.input_projection(
            torch.cat([x_t_prevs, x_ts], dim=-1)
        ).transpose(1, 2)
        diffusion_step = self.mlp(self.diffusion_embedding(t)).unsqueeze(-1)
        if self.multi_speaker:
            speaker_emb = self.spk_mlp(self.speaker_emb(s)).unsqueeze(-1)

        cond_feats = []
        uncond_feats = []
        for layer in self.conv_block:
            x = F.leaky_relu(layer(x), 0.2)
            cond_feats.append(x)
            uncond_feats.append(x)

        x_cond = (x + diffusion_step + speaker_emb) \
            if self.multi_speaker else (x + diffusion_step)
        x_uncond = x

        for layer in self.cond_conv_block:
            x_cond = F.leaky_relu(layer(x_cond), 0.2)
            cond_feats.append(x_cond)

        for layer in self.uncond_conv_block:
            x_uncond = F.leaky_relu(layer(x_uncond), 0.2)
            uncond_feats.append(x_uncond)
        return cond_feats, uncond_feats


if __name__ == "__main__":
    # Smoke test: one G + D training step and one inference pass on random data (CPU)
    # python -m modules.DiffGAN_ZSTTS
    import yaml
    import numpy as np
    from modules.Loss import Loss
    from modules.CollateFN import Collate_FN
    from utils.tools import to_device
    from utils.model import generator_inputs, discriminate, discriminator_loss

    torch.manual_seed(0)
    configs = [yaml.safe_load(open(f"config/libri-360/{n}.yaml", encoding="utf-8"))
               for n in ("preprocess", "model", "train")]
    p_cfg, m_cfg, t_cfg = configs
    gen, disc = Generator(m_cfg, p_cfg, t_cfg), Discriminator(p_cfg, m_cfg, t_cfg)
    loss_fn = Loss(p_cfg, m_cfg)
    rng = np.random.default_rng(0)

    def fake_sample(n_phones, speaker):
        dur = rng.integers(1, 8, n_phones)
        return {"id": "x", "speaker": speaker, "raw_text": "x",
                "text": rng.integers(1, 80, n_phones), "duration": dur,
                "mel": rng.uniform(-11, 2, (dur.sum(), 80)).astype(np.float32),
                "pitch": rng.normal(size=dur.sum()), "energy": rng.normal(size=dur.sum())}

    samples = []
    for n, spk in ((20, 3), (14, 7)):
        sample, ref = fake_sample(n, spk), fake_sample(n + 5, spk)
        sample.update(ref_mel=ref["mel"], ref_text=ref["text"], ref_duration=ref["duration"])
        samples.append(sample)
    batch = to_device(Collate_FN()(samples), "cpu")
    assert batch["ref_phonemes"].shape == batch["ref_mels"].shape[:2]

    pred = gen(**generator_inputs(batch))
    assert pred["predicted_x0"].shape == batch["mels"].shape
    loss_d = discriminator_loss(loss_fn, *discriminate(disc, batch, pred, detach=True))
    loss_d.backward()
    assert all(p.grad is None for p in gen.parameters()), "D loss must not reach the generator"
    loss_g, losses = loss_fn(batch, pred, *discriminate(disc, batch, pred))
    loss_g.backward()
    assert torch.isfinite(loss_g) and torch.isfinite(loss_d), losses
    print("train step ok:", {k: round(v, 3) for k, v in losses.items()})

    gen.eval()
    with torch.no_grad():
        inputs = {**generator_inputs(batch), "mels": None, "mel_lengths": None,
                  "max_mel_length": None, "p_targets": None, "e_targets": None, "d_targets": None}
        out = gen(**inputs)
    assert out["predicted_x0"].shape[-1] == 80 and torch.isfinite(out["predicted_x0"]).all()
    print("inference ok:", tuple(out["predicted_x0"].shape))
