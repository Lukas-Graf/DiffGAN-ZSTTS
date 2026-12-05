# DiffGAN-ZSTTS

![Python](https://img.shields.io/badge/python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

PyTorch implementation of [DiffGAN-ZSTTS](https://www.nature.com/articles/s41598-025-90507-0), a zero-shot
multi-speaker TTS model, trained on **English** and **German**.

![DiffGAN-ZSTTS Architecture](doc/diffgan-zstts-architecture.png)

- **Phoneme encoder:** SE-Res2FFT blocks
- **Speaker encoder:** multi-head reference attention with an SE-Block, built on [CDFSE](https://arxiv.org/pdf/2204.00990)
- **Variance adaptor:** duration, pitch and energy, as in [FastSpeech2](https://arxiv.org/pdf/2006.04558)
- **Decoder:** denoising diffusion GAN with a JCU discriminator
- **Vocoder:** HiFi-GAN ([speechbrain](https://huggingface.co/speechbrain/tts-hifigan-libritts-22050Hz), downloaded automatically)

## Contents

- [Updates](#updates)
- [TODO](#todos)
- [Results](#results)
- [Setup](#setup)
- [Data](#data)
- [Training](#training)
- [Synthesis](#synthesis)
- [Evaluation](#evaluation)
- [Project structure](#project-structure)
- [License](#license)

## Updates

- **2026/12/05:** multilingual setup (English + German)
- **2026/08/19:** first version of DiffGAN-ZSTTS

## TODO

- [ ] Finish code documentation
- [ ] Lint code
- [ ] Upload model checkpoints to huggingface
- [ ] Create a website for samples

## Results

Unseen speakers from LibriTTS dev-clean, WER from Whisper large-v3 on zero-shot synthesized recordings, speaker similarity (SIM) from ECAPA on zero-shot synthesized recordings.

| Model                 | Steps | WER ↓  | SIM ↑ |
| --------------------- | ----- | ------ | ----- |
| GT                    | /     | 1.93 % | 0.69  |
| English (`libri-360`) | 295k  | 7.96 % | 0.226 |

In the original paper (DiffGAN-ZSTTS), they achieved a cosine similarity of 0.78 for unseen speakers, which is higher than ground truth and therefore questionable ... (my opinion).

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
echo "HF_TOKEN=<your token>" > .env      # Hugging Face token for the datasets

python -m modules.DiffGAN_ZSTTS           # smoke test on fake data (CPU)
```

For preprocessing you also need [Montreal Forced Aligner](https://montreal-forced-aligner.readthedocs.io)
in a conda env called `aligner`.

On Colab, use [`colab.ipynb`](colab.ipynb).

## Data

Every dataset has its own folder in `config/` with `preprocess.yaml`, `model.yaml` and `train.yaml`.

| Config            | Language | Data                           |
| ----------------- | -------- | ------------------------------ |
| `libri-dev`       | en       | LibriTTS dev-clean (debugging) |
| `libri-100`       | en       | LibriTTS train-clean-100       |
| `libri-360`       | en       | LibriTTS train-clean-360       |
| `cml-train-de`    | de       | CML-TTS German                 |
| `libri-cml-joint` | en + de  | `libri-360` + `cml-train-de`   |

Training loads the preprocessed datasets from the Hugging Face Hub: set `dataset.name` and `dataset.val_name`
in `train.yaml` to your repos. To preprocess a dataset (prepare → MFA alignment → features):

```bash
bash preprocessing-pipeline.sh config/libri-360/preprocess.yaml libritts
bash preprocessing-pipeline.sh config/cml-train-de/preprocess.yaml huggingface
```

> **Note:** The English lexicon is not in the repo. See [`data/README.md`](data/README.md) for how to get it.

## Training

Replace every `"your-path"` in `train.yaml` (checkpoint, log and result paths, datasets), then:

```bash
python train.py -p config/libri-360/preprocess.yaml -m config/libri-360/model.yaml -t config/libri-360/train.yaml
```

Add `--restore_step N` to resume training.

**Multilingual:** start from an English checkpoint:

```bash
C=config/libri-cml-joint
python data/merge_meta.py -t $C/train.yaml -o data/meta/libri-cml-joint
python -m utils.convert_checkpoint --ckpt_path <en ckpt dir> --step 295000 -p $C/preprocess.yaml -m $C/model.yaml -t $C/train.yaml -o <out dir>
python train.py -p $C/preprocess.yaml -m $C/model.yaml -t $C/train.yaml --init_from <out dir>
```

## Synthesis

Each line of the source file is `reference_audio|text|language` (`en` or `de`):

```bash
python synthesize.py --restore_step 295000 --source sentences.txt \
  -p config/libri-360/preprocess.yaml -m config/libri-360/model.yaml -t config/libri-360/train.yaml
```

`--pitch_control`, `--energy_control` and `--duration_control` scale pitch, volume and speed.

## Evaluation

WER and speaker similarity for one or more checkpoints on the raw LibriTTS dev-clean:

```bash
python evaluate.py --restore_steps 200000 295000 --corpus data/LibriTTS/dev-clean \
  -p config/libri-360/preprocess.yaml -m config/libri-360/model.yaml -t config/libri-360/train.yaml
```

`diagnose.py` finds the stage (durations, pitch/energy, vocoder) that makes a checkpoint unintelligible.

## Project structure

```text
config/          configs per dataset
data/            speaker/stats meta files and dataset scripts
modules/         model: generator, discriminator, encoders, variance adaptor, diffusion, losses, dataset
preprocessing/   MFA preparation, feature extraction, text frontend (en, de)
utils/           layers, model setup, checkpoints, logging
train.py · synthesize.py · evaluate.py · diagnose.py
```

## License

[MIT](LICENSE)
