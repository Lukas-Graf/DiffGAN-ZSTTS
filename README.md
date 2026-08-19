# Prompt-Driven-ZS-VC

This is a PyTorch implementation of [DiffGAN-ZSTTS](https://www.nature.com/articles/s41598-025-90507-0). DiffGAN-ZSTTS is based on [FastSpeech2](https://arxiv.org/pdf/2006.04558) and also implements components from [CDFSE](https://arxiv.org/pdf/2204.00990).
![DiffGAN-ZSTTS Architecture](doc/diffgan-zstts-architecture.png)

# Updates

- 2026/08/19: Initial Commit of DiffGAN-ZSTTS

# Setup

1. Create a python environment and activate it
   `python3 -m venv venv && source venv/bin/activate`
2. Install the requirements `pip install -r requirements.txt`

# Notes

The implementation is not fully working yet! The training is already running but when it comes to inference, the code is not implemented yet. Also see the open issues.
