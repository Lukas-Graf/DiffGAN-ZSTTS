"""
TBD
"""
import os
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import matplotlib
from matplotlib import pyplot as plt

matplotlib.use("Agg")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def to_device(data, device):
    """
    Move the tensor values to device.

    Non-tensor metadata such as IDs and raw texts is preserved.
    """

    tensor_dtypes = {
        "texts": torch.long,
        "texts_lengths": torch.long,
        "ref_mels": torch.float32,
        "ref_mel_lens": torch.long,
        "ref_phonemes": torch.long,
        "mels": torch.float32,
        "mel_lengths": torch.long,
        "p_targets": torch.float32,
        "e_targets": torch.float32,
        "d_targets": torch.long,
        "speakers": torch.long,
    }

    # Copy the dictionary so the original batch is not modified.
    batch = data.copy()

    for key, dtype in tensor_dtypes.items():
        if batch.get(key) is not None:
            batch[key] = torch.as_tensor(
                batch[key],
                dtype=dtype,
                device=device,
            )

    return batch

def detach_all(obj):
    """
    TBD
    """
    if isinstance(obj, torch.Tensor):
        return obj.detach()
    elif isinstance(obj, dict):
        return {k: detach_all(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return type(obj)(detach_all(v) for v in obj)
    return obj

def get_mask_from_lengths(lengths, max_len=None):
    """
    TBD
    """
    batch_size = lengths.shape[0]
    if max_len is None:
        max_len = torch.max(lengths).item()

    ids = torch.arange(0, max_len).unsqueeze(0).expand(batch_size, -1).to(DEVICE)
    mask = ids >= lengths.unsqueeze(1).expand(-1, max_len)

    return mask

def expand(values, durations):
    """
    TBD
    """
    out = list()
    for value, d in zip(values, durations):
        out += [value] * max(0, int(d))
    return np.array(out)

def plot_mel(data, stats, titles):
    """
    TBD
    """
    fig, axes = plt.subplots(len(data), 1, squeeze=False)
    if titles is None:
        titles = [None for i in range(len(data))]
    pitch_min, pitch_max, pitch_mean, pitch_std, energy_min, energy_max = stats
    pitch_min = pitch_min * pitch_std + pitch_mean
    pitch_max = pitch_max * pitch_std + pitch_mean

    def add_axis(fig, old_ax):
        """
        TBD
        """
        ax = fig.add_axes(old_ax.get_position(), anchor="W")
        ax.set_facecolor("None")
        return ax

    for i, d_point in enumerate(data):
        mel, pitch, energy = d_point
        pitch = pitch * pitch_std + pitch_mean
        axes[i][0].imshow(mel, origin="lower")
        axes[i][0].set_aspect(2.5, adjustable="box")
        axes[i][0].set_ylim(0, mel.shape[0])
        axes[i][0].set_title(titles[i], fontsize="medium")
        axes[i][0].tick_params(labelsize="x-small", left=False, labelleft=False)
        axes[i][0].set_anchor("W")

        ax1 = add_axis(fig, axes[i][0])
        ax1.plot(pitch, color="tomato")
        ax1.set_xlim(0, mel.shape[1])
        ax1.set_ylim(0, pitch_max)
        ax1.set_ylabel("F0", color="tomato")
        ax1.tick_params(
            labelsize="x-small", colors="tomato", bottom=False, labelbottom=False
        )

        ax2 = add_axis(fig, axes[i][0])
        ax2.plot(energy, color="darkviolet")
        ax2.set_xlim(0, mel.shape[1])
        ax2.set_ylim(energy_min, energy_max)
        ax2.set_ylabel("Energy", color="darkviolet")
        ax2.yaxis.set_label_position("right")
        ax2.tick_params(
            labelsize="x-small",
            colors="darkviolet",
            bottom=False,
            labelbottom=False,
            left=False,
            labelleft=False,
            right=True,
            labelright=True,
        )

    return fig

def pad_1D(inputs, PAD=0):
    """
    TBD
    """
    def pad_data(x, length, PAD):
        x_padded = np.pad(
            x, (0, length - x.shape[0]), mode="constant", constant_values=PAD
        )
        return x_padded

    max_len = max((len(x) for x in inputs))
    padded = np.stack([pad_data(x, max_len, PAD) for x in inputs])

    return padded

def pad_2D(inputs, maxlen=None):
    """
    TBD
    """
    def pad(x, max_len):
        PAD = 0
        if np.shape(x)[0] > max_len:
            raise ValueError("not max_len")

        s = np.shape(x)[1]
        x_padded = np.pad(
            x, (0, max_len - np.shape(x)[0]), mode="constant", constant_values=PAD
        )
        return x_padded[:, :s]

    if maxlen:
        output = np.stack([pad(x, maxlen) for x in inputs])
    else:
        max_len = max(np.shape(x)[0] for x in inputs)
        output = np.stack([pad(x, max_len) for x in inputs])

    return output

def pad(input_ele, mel_max_length=None):
    """
    TBD
    """
    if mel_max_length:
        max_len = mel_max_length
    else:
        max_len = max([input_ele[i].size(0) for i in range(len(input_ele))])

    out_list = []
    for batch in input_ele:
        one_batch_padded = 0.0
        if len(batch.shape) == 1:
            one_batch_padded = F.pad(
                batch, (0, max_len - batch.size(0)), "constant", 0.0
            )
        elif len(batch.shape) == 2:
            one_batch_padded = F.pad(
                batch, (0, 0, 0, max_len - batch.size(0)), "constant", 0.0
            )
        out_list.append(one_batch_padded)
    out_padded = torch.stack(out_list)
    return out_padded

def log(logger, step=None, losses=None, fig=None, audio=None,
        sampling_rate=22050, tag="", prefix="Loss"):
    if losses is not None:
        for l_name, l_value in losses.items():
            logger.add_scalar(f"{prefix}/{l_name}", l_value, step)

    if fig is not None:
        logger.add_figure(tag, fig)

    if audio is not None:
        logger.add_audio(
            tag,
            audio / max(abs(audio)),
            global_step=step,
            sample_rate=sampling_rate,
        )

def init_logger(train_config):
    print("Initializing Loggers ...\n")
    for p in train_config["path"].values():
        os.makedirs(p, exist_ok=True)
    train_log_path = os.path.join(train_config["path"]["log_path"], "train")
    val_log_path = os.path.join(train_config["path"]["log_path"], "val")
    os.makedirs(train_log_path, exist_ok=True)
    os.makedirs(val_log_path, exist_ok=True)
    train_logger = SummaryWriter(train_log_path)
    val_logger = SummaryWriter(val_log_path)

    return train_logger, val_logger, train_log_path, val_log_path

def get_train_params(train_config, user_args):
    t_params: dict = {
        "epoch" : 1,
        "step" : user_args.restore_step + 1,
        "warmup" : train_config["step"]["warmup"],
        "val_step" : train_config["step"]["val_step"],
        "synth_step" : train_config["step"]["synth_step"],
        "save_step" : train_config["step"]["save_step"],
        "log_step" : train_config["step"]["log_step"],
        "total_step" : train_config["step"]["total_step"]
    }
    return t_params

def get_nr_speakers(model_config):
    # speakers for speaker_encoder
    with open(
        os.path.join(model_config["meta_jsons_path"], "speakers.json"),
        "r",
        encoding="utf-8"
    ) as f:
        n_speaker = len(json.load(f))
    return n_speaker
