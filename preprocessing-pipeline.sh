#!/bin/bash

# Exit immediately if any command fails
set -e

# Set variables
CONFIG_PATH=config/preprocess.yaml
PREP_ALIGN_PATH=data/LibriTTS-Dev-Prep/LibriTTS-PrepAlign
LEXICON_PATH=data/libritts-lexicon.txt
OUT_MFA_PATH=data/LibriTTS-Dev-Prep/LibriTTS-TextGrid

echo "=== Starting Preprocessing Pipeline ==="

# 1. Activate the Virtual Environment
echo "Activating virtual environment..."
source venv/bin/activate

# Optional: Verify you are using the correct Python binary
echo "Using Python: $(which python)"

# Step 1: Prepare alignment
echo "[1/2] Running prepare_align.py..."
python preprocessing/prepare_align.py $CONFIG_PATH


echo "Deactivating venv and activating conda aligner"
# Deactivate venv
deactivate
#Activate conda environment
source ~/Software/miniconda3/bin/activate # Initialize conda
conda activate aligner


# Step 2: MFA Alignment (Skipped for now)
echo "[MFA] Running MFA alignment..."
# mfa align data/ corpus/ lexicon.txt english_us_arpa output/
mfa align $PREP_ALIGN_PATH $LEXICON_PATH english_us_arpa $OUT_MFA_PATH --clean

# Step 3: Preprocessing
echo "[2/2] Running preprocess.py..."
python preprocessing/preprocess.py $CONFIG_PATH 

echo "=== Pipeline completed successfully! ==="