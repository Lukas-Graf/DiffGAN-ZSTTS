"""
TBD
"""
import os
import json
from typing import Any

import torch
from torch import nn

from .tools import expand, plot_mel, log
from modules.DiffGAN_ZSTTS import Generator
from modules.DiffGAN_ZSTTS import Discriminator

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


#-------------------TRAINING SETUP-------------------#
def weights_init(m):
    if isinstance(m, nn.Conv1d):
        m.weight.data.normal_(0.0, 0.02)
        if m.bias is not None:
            m.bias.data.zero_()

def get_models(p_config, m_config, t_config, device,
               restore_step: None, train: bool =True, init_from: str = None) -> tuple:
    print("Initializing Models and Optimizers ...\n")
    # if want to load model
    generator = Generator(m_config, p_config, t_config).to(device)
    discriminator = Discriminator(p_config, m_config, t_config).to(device)

    # Apply weight intialization
    discriminator.apply(weights_init)
    if restore_step:
        print(f"Loading checkpoint: {restore_step}")
        gen_ckpt_path = os.path.join(
            t_config["path"]["ckpt_path"],
            f"generator_{restore_step}.pth.tar",
        )
        gen_ckpt = torch.load(gen_ckpt_path)
        generator.load_state_dict(gen_ckpt["model"])

        disc_ckpt_path = os.path.join(
            t_config["path"]["ckpt_path"],
            f"discriminator_{restore_step}.pth.tar",
        )
        disc_ckpt = torch.load(disc_ckpt_path)
        discriminator.load_state_dict(disc_ckpt["model"])
    elif init_from:
        # Warm start from converted weights (utils/convert_checkpoint.py), no optimizer state
        print(f"Initializing weights from: {init_from}")
        generator.load_state_dict(
            torch.load(os.path.join(init_from, "generator_init.pth.tar"))["model"]
        )
        discriminator.load_state_dict(
            torch.load(os.path.join(init_from, "discriminator_init.pth.tar"))["model"]
        )

    if train:
        # Paper: Adam with betas (0.5, 0.9), eps 1e-9
        optimizer_g = torch.optim.Adam(
            generator.parameters(),
            lr=t_config["optimizer_generator"]["lr"],
            betas=tuple(t_config["optimizer_generator"]["betas"]),
            eps=t_config["optimizer_generator"]["eps"],
            weight_decay=t_config["optimizer_generator"]["weight_decay"]
        )

        optimizer_d = torch.optim.Adam(
            discriminator.parameters(),
            lr=t_config["optimizer_discriminator"]["lr"],
            betas=tuple(t_config["optimizer_discriminator"]["betas"]),
            eps=t_config["optimizer_discriminator"]["eps"],
            weight_decay=t_config["optimizer_discriminator"]["weight_decay"]
        )

        if restore_step:
            optimizer_g.load_state_dict(gen_ckpt["optimizer"])
            optimizer_d.load_state_dict(disc_ckpt["optimizer"])

        # DiffGAN-TTS: exponential lr decay, stepped every step_size steps
        sdl_config = t_config["lr_scheduler"]
        scheduler_g = torch.optim.lr_scheduler.StepLR(
            optimizer_g, step_size=sdl_config["step_size"], gamma=sdl_config["gamma"]
        )
        scheduler_d = torch.optim.lr_scheduler.StepLR(
            optimizer_d, step_size=sdl_config["step_size"], gamma=sdl_config["gamma"]
        )
        # Checkpoints from before the scheduler have no state -> decay starts at restore_step
        if restore_step and "scheduler" in gen_ckpt:
            scheduler_g.load_state_dict(gen_ckpt["scheduler"])
            scheduler_d.load_state_dict(disc_ckpt["scheduler"])

        generator.train()
        discriminator.train()
        return generator, discriminator, optimizer_g, optimizer_d, scheduler_g, scheduler_d

    generator.eval()
    generator.requires_grad_ = False
    discriminator.eval()
    discriminator.requires_grad_ = False
    return generator, discriminator

GEN_INPUTS = (
    "texts", "texts_lengths", "max_texts_length", "ref_mels", "ref_mel_lens",
    "mels", "mel_lengths", "max_mel_length", "p_targets", "e_targets", "d_targets",
)

def generator_inputs(batch: dict) -> dict:
    """ Keyword arguments for Generator.forward from a batch """
    return {key: batch[key] for key in GEN_INPUTS}

def discriminate(discriminator, batch: dict, pred_gen: dict, detach: bool = False) -> tuple:
    """
    Discriminator outputs for the real tuple (x_{t-1}, x_t) and the fake tuple (x'_{t-1}, x_t),
    conditioned on diffusion step t and speaker label s.
    detach=True for the discriminator update -> no gradients into the generator.
    """
    s = batch["speakers"]
    t = pred_gen["diffusion_step"]
    x_ts = pred_gen["x_ts"]
    x_t_prev_preds = pred_gen["x_t_prev_preds"].detach() if detach else pred_gen["x_t_prev_preds"]
    d_real = discriminator(x_ts, pred_gen["x_t_prevs"], s, t)
    d_fake = discriminator(x_ts, x_t_prev_preds, s, t)
    return d_real, d_fake

def discriminator_loss(loss_fn, d_real, d_fake):
    """ L_D (Eq. 18) on the last (logit) layer of cond and uncond outputs """
    (real_cond, real_uncond), (fake_cond, fake_uncond) = d_real, d_fake
    loss_real, loss_fake = loss_fn.d_loss_fn(real_cond[-1], real_uncond[-1], fake_cond[-1], fake_uncond[-1])
    return loss_real + loss_fake

#-------------------Evaluation Step-------------------#
def evaluate(models, val_loaders, step, val_logger,
             p_config, m_config, is_warmup, vocoder=None, inference=None):
    """
    Evaluates the Generator and Discriminator on the validation dataset.

    Parameters:
        models (tuple): (generator, discriminator, loss_fn)
        val_loaders (dict[str, DataLoader]): validation loader per language (train.py:prep_val_loaders)
        step (int): Current global step
        val_logger (SummaryWriter): Tensorboard logger for validation
        inference (dict | None): fixed inference clips (inference_clips), logged at every call

    Returns:
        str: Formatted evaluation message for logging
    """
    from utils.tools import to_device, log

    generator, discriminator, loss_fn = models
    generator.eval()
    discriminator.eval()

    # Loss sums per language; "Loss/..." = all languages (weighted by samples), "Loss_<lang>/..." per language
    sums, counts = {}, {}
    with torch.no_grad():
        for language, val_loader in val_loaders.items():
            sums[language], counts[language] = {}, 0
            for batch in val_loader:
                batch = to_device(batch, DEVICE)
                pred_gen: dict[str, Any] = generator(**generator_inputs(batch))

                d_real = d_fake = None
                if not is_warmup:
                    d_real, d_fake = discriminate(discriminator, batch, pred_gen)
                _loss_g, loss_dict = loss_fn(batch, pred_gen, d_real, d_fake, validation=True)
                if not is_warmup:
                    loss_dict["d_loss"] = discriminator_loss(loss_fn, d_real, d_fake).item()

                current_batch_size = batch["mels"].size(0)
                counts[language] += current_batch_size
                for key, val in loss_dict.items():
                    sums[language][key] = sums[language].get(key, 0.0) + val * current_batch_size

        if vocoder is not None and inference is not None:
            log_inference_clips(generator, inference, vocoder, p_config, val_logger, step)

    generator.train()
    discriminator.train()

    total = sum(counts.values())
    loss_means = {
        key: sum(sums[lang].get(key, 0.0) for lang in sums) / total for key in next(iter(sums.values()))
    }
    log(val_logger, step, losses=loss_means)
    message = f"Validation Step {step}: " + " | ".join(f"{k}: {v:.4f}" for k, v in loss_means.items())

    if len(val_loaders) > 1:
        for language in sums:
            lang_means = {key: val / counts[language] for key, val in sums[language].items()}
            log(val_logger, step, losses=lang_means, prefix=f"Loss_{language}")
            message += f"\n  {language} ({counts[language]}): " + " | ".join(
                f"{k}: {v:.4f}" for k, v in lang_means.items()
            )

    # Denoising clip of the last batch (noised real mel, not synthesis)
    if vocoder is not None:
        _meta_dict = synth_one_sample(
            batch,
            pred_gen,
            vocoder,
            p_config,
            m_config,
            val_logger,
            step,
            "Validation"
        )

    return message

#-------------------Fixed inference clips-------------------#
def inference_clips(dataset, max_ref_len: int, seed: int = 1234,
                    min_frames: int = 260, max_frames: int = 690) -> dict:
    """
    One fixed (target, reference) pair per validation source (language), chosen once with a seed:
    targets of ~3-8 s (min_frames-max_frames at 22050 Hz / hop 256), so every val step synthesizes
    the same texts with the same reference voices. Phonemes come from the dataset (no G2P).
    References are cut to their first max_ref_len frames (DatasetVal does the same).
    """
    clips = {}
    for language, start, end in dataset.source_ranges:
        target, ref = dataset.inference_pair(start, end, seed, min_frames, max_frames)
        target_row, ref_row = dataset[target], dataset.ds[ref]
        clips[language] = {
            "id": target_row["id"],
            "raw_text": str(target_row["raw_text"]),
            "text": target_row["text"], # phoneme IDs
            "mel": target_row["mel"],
            "ref_id": ref_row["id"],
            "ref_raw_text": str(ref_row["raw_text"]),
            "ref_mel": ref_row["mel"][:max_ref_len],
        }
        print(f"Inference clip {language}: text of {clips[language]['id']}, voice of {clips[language]['ref_id']}")
    return clips

def log_inference_clips(generator, clips: dict, vocoder, p_config, logger, step) -> None:
    """
    Real synthesis (text + reference mel only, as synthesize.py) of every text x voice combination
    of the fixed clips: same language (e.g. en_text-en_voice) and cross-lingual (en_text-de_voice).
    The tags stay the same at every step, so TensorBoard shows one clip per tag with a step slider.
    The references and the vocoded targets (ground truth of the same-language clips) are logged too.
    """
    sampling_rate = p_config["preprocessing"]["audio"]["sampling_rate"]

    def to_tensor(x, dtype):
        return torch.as_tensor(x, dtype=dtype, device=DEVICE).unsqueeze(0)

    def vocode(mel):
        mel = to_tensor(mel, torch.float32)
        return synth_samples(
            {"predicted_x0": mel, "mel_lengths": torch.tensor([mel.shape[1]], device=DEVICE)},
            p_config, vocoder
        )[0]

    for language, clip in clips.items():
        logger.add_text(
            f"Inference/{language}",
            f"text ({clip['id']}): {clip['raw_text']}  \nvoice ({clip['ref_id']}): {clip['ref_raw_text']}",
            step,
        )
        log(logger, step, audio=vocode(clip["ref_mel"]), sampling_rate=sampling_rate,
            tag=f"Inference/{language}_voice_reference")
        log(logger, step, audio=vocode(clip["mel"]), sampling_rate=sampling_rate,
            tag=f"Inference/{language}_text_target")

    for text_lang, text_clip in clips.items():
        for voice_lang, voice_clip in clips.items():
            pred_gen = generator(
                texts=to_tensor(text_clip["text"], torch.long),
                texts_lengths=torch.tensor([len(text_clip["text"])], device=DEVICE),
                max_texts_length=len(text_clip["text"]),
                ref_mels=to_tensor(voice_clip["ref_mel"], torch.float32),
                ref_mel_lens=torch.tensor([voice_clip["ref_mel"].shape[0]], device=DEVICE),
            )
            # Early in training all predicted durations can round to 0 -> nothing to vocode
            if pred_gen["mel_lengths"][0].item() > 0:
                log(logger, step, audio=synth_samples(pred_gen, p_config, vocoder)[0],
                    sampling_rate=sampling_rate, tag=f"Inference/{text_lang}_text-{voice_lang}_voice")

#-------------------Save Step-------------------#
def save_step(step: int, models: dict, optimizers: dict, schedulers: dict,
              train_config: dict, warmup: bool) -> None:
    """
    TBD
    """
    for n in ["generator", "discriminator"]:
        torch.save(
            {
                "model": models[n].state_dict(),
                "optimizer": optimizers[n].state_dict(),
                "scheduler": schedulers[n].state_dict()
            },
            os.path.join(
                train_config["path"]["ckpt_path"],
                f"{n}_{step}.pth.tar"
            )
        )
        # Break if warmup
        if warmup:
            break
    print("Model saved successfully")

#-------------------Synthesize Step-------------------#
def synth_one_sample(batch, pred_gen, vocoder, p_config,
                     m_config, logger, step, logger_name) -> dict:
    """
    Uses "predicted_x0" (denormalized mel), "texts_lengths" and "mel_lengths"
    of the generator output (see Generator.forward). With real mels as input this is one
    denoising step of the noised target, not synthesis -> see log_inference_clips.
    """
    basename = batch["ids"][0]
    src_len = pred_gen["texts_lengths"][0].item()
    mel_len = pred_gen["mel_lengths"][0].item()
    mel_target = batch["mels"][0, :mel_len].detach().transpose(0, 1)
    mel_prediction = pred_gen["predicted_x0"][0, :mel_len].detach().transpose(0, 1)
    duration = batch["d_targets"][0, :src_len].detach().cpu().numpy()

    if p_config["preprocessing"]["pitch"]["feature"] == "phoneme_level":
        pitch = batch["p_targets"][0, :src_len].detach().cpu().numpy()
        pitch = expand(pitch, duration)
        energy = batch["e_targets"][0, :src_len].detach().cpu().numpy()
        energy = expand(energy, duration)
    else: # -> This is frame level
        pitch = batch["p_targets"][0, :mel_len].detach().cpu().numpy()
        energy = batch["e_targets"][0, :mel_len].detach().cpu().numpy()

    with open(
        os.path.join(m_config["meta_jsons_path"], "stats.json")
    ) as f:
        stats = json.load(f)
        stats = stats["pitch"] + stats["energy"][:2]

    # TODO: Shouldnt the predicted pitch, energy be plotted?
    fig = plot_mel(
        [
            (mel_prediction.cpu().numpy(), pitch, energy),
            (mel_target.cpu().numpy(), pitch, energy),
        ],
        stats,
        ["Denoised Spectrogram", "Ground-Truth Spectrogram"],
    )

    # Wav reconstruciton
    if vocoder is not None:
        mel_predictions = pred_gen["predicted_x0"].transpose(1, 2)
        lengths = pred_gen["mel_lengths"] * p_config["preprocessing"]["stft"]["hop_length"]

        wav_prediction = vocoder_infer(
            mel_predictions,
            vocoder,
            p_config,
            lengths=lengths
        )
        wav_reconstruction = vocoder_infer(
            mel_target,
            vocoder,
            p_config,
            lengths=lengths
        )

        # Extract the single numpy array from the list:
        wav_prediction = wav_prediction[0] if isinstance(wav_prediction, list) else wav_prediction
        wav_reconstruction = wav_reconstruction[0] if isinstance(wav_reconstruction, list) else wav_reconstruction

    else:
        wav_reconstruction = wav_prediction = None

    # Logging
    if logger_name is not None:
        sampling_rate = p_config["preprocessing"]["audio"]["sampling_rate"]
        log(
            logger,
            fig=fig,
            tag=f"{logger_name}/step_{step}_{basename}",
        )
        log(
            logger,
            audio=wav_reconstruction,
            sampling_rate=sampling_rate,
            tag=f"{logger_name}/step_{step}_{basename}_reconstructed",
        )
        log(
            logger,
            audio=wav_prediction,
            sampling_rate=sampling_rate,
            tag=f"{logger_name}/step_{step}_{basename}_denoised",
        )

    return {
        "fig" : fig,
        "wav_reconstruction" : wav_reconstruction,
        "wav_prediction" : wav_prediction,
        "tag" : basename
    }

def synth_samples(pred_gen, p_config, vocoder):
    if isinstance(pred_gen, dict):
        pred_x0 = pred_gen["predicted_x0"]          # Shape: [B, T_max, 80]
        mel_lengths = pred_gen["mel_lengths"]        # Shape: [B]
    else:
        raise TypeError("pred_gen has to be of type (dict)")
    hop_length = p_config["preprocessing"]["stft"]["hop_length"]

    wav_predictions = []
    for i in range(pred_x0.size(0)):
        valid_len = mel_lengths[i].item()

        # 1. Trim to valid audio frame length
        # 2. Add batch dim -> [1, valid_len, 80]
        # 3. Transpose to [1, 80, valid_len] for HiFi-GAN
        mel_sample = pred_x0[i, :valid_len, :].unsqueeze(0).transpose(1, 2)
        sample_audio_length = valid_len * hop_length

        wav = vocoder_infer(
            mel_sample,
            vocoder,
            p_config,
            lengths=[sample_audio_length]
        )

        if isinstance(wav, list):
            wav = wav[0]
        wav_predictions.append(wav)

    return wav_predictions

#-------------------VOCODE STUFF-------------------#
def get_vocoder(m_config):
    from speechbrain.inference.vocoders import HIFIGAN
    # source is huggingface path to vocoder
    vocoder = HIFIGAN.from_hparams(
        source="speechbrain/tts-hifigan-libritts-22050Hz",
        savedir=os.path.join(m_config["vocoder"]["save_dir"]),
        run_opts={"device":"cuda" if DEVICE == "cuda" else "cpu"}
    )

    return vocoder

def vocoder_infer(mels, vocoder, preprocess_config, lengths=None):
    """
    Inference mode of vocoder -> Has to be optimized yet
    """
    with torch.no_grad():
        mel_channels: int = preprocess_config["preprocessing"]["mel"]["n_mel_channels"]
        if mels.dim() == 2:
            mels = mels.unsqueeze(0)
            if mels.size(1) != mel_channels:
                mels = mels.transpose(1, 2)
        elif mels.dim() == 3 and mels.size(1) != mel_channels:
            mels = mels.transpose(1, 2)

        wavs = vocoder(mels).squeeze(1)

    wavs = (
        wavs.cpu().numpy()
        * preprocess_config["preprocessing"]["audio"]["max_wav_value"]
    ).astype("int16")
    wavs = [wav for wav in wavs]

    if lengths is not None:
        if isinstance(lengths, torch.Tensor):
            lengths = lengths.detach().cpu().squeeze().view(-1).tolist()
        elif not isinstance(lengths, list):
            lengths = [lengths]

        for i in range(len(wavs)):
            if i < len(lengths):
                target_len = lengths[i][0] if isinstance(lengths[i], list) else lengths[i]
                wavs[i] = wavs[i][: int(target_len)]

    return wavs
