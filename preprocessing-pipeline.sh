#!/bin/bash

# Exit immediately if any command fails
set -e

# Run via -> bash preprocessing-pipeline.sh <config> <source> [parquet_file]
#   source: libritts | parquet | huggingface
#   e.g.  bash preprocessing-pipeline.sh config/libri-360/preprocess.yaml libritts
#         bash preprocessing-pipeline.sh config/cml-train-de/preprocess.yaml huggingface
CONFIG_PATH="${1:-config/libri-360/preprocess.yaml}"
SOURCE="${2:-libritts}"
PARQUET_FILE="$3"

echo "=== Starting Preprocessing Pipeline ==="

# Activate the Virtual Environment
echo "Activating virtual environment..."
source venv/bin/activate

# Printing python version
echo "Using Python: $(which python)"

# Read paths and MFA settings from the config
cfg() {
    python -c "import yaml; c = yaml.safe_load(open('$CONFIG_PATH')); v = c$1; print('' if v is None else v)"
}
LEXICON_PATH=$(cfg "['path']['lexicon_path']")
PREP_ALIGN_PATH=$(cfg "['path']['raw_path']")
OUT_MFA_PATH=$(cfg "['path']['text_grid_path']")
ACOUSTIC_MODEL=$(cfg "['mfa']['acoustic_model']")
G2P_MODEL=$(cfg "['mfa']['g2p_model']")
NUM_JOBS=$(cfg "['mfa']['num_jobs']")

# Step 1: Prepare alignment
echo "[1/3] Running prepare_align.py (source: $SOURCE)..."
if [ "$SOURCE" = "parquet" ]; then
    python preprocessing/prepare_align.py -c "$CONFIG_PATH" -s parquet -p "$PARQUET_FILE"
else
    python preprocessing/prepare_align.py -c "$CONFIG_PATH" -s "$SOURCE"
fi


echo "Deactivating venv and activating conda aligner"
# Deactivate venv
deactivate
#Activate conda environment
eval "$(~/Software/miniconda3/bin/conda shell.bash hook)"
conda activate aligner

# Download pretrained MFA models given by name (not by path) if missing
ensure_model() {
    local type="$1" name="$2"
    if [ -n "$name" ] && [ ! -e "$name" ] && ! mfa model list "$type" | grep -q "'$name'"; then
        echo "Downloading MFA $type model $name..."
        mfa model download "$type" "$name"
    fi
}
ensure_model dictionary "$LEXICON_PATH"
ensure_model acoustic "$ACOUSTIC_MODEL"
ensure_model g2p "$G2P_MODEL"

# Step 2: MFA Alignment
echo "[2/3] Running MFA alignment..."
# mfa align corpus/ lexicon acoustic_model output/ [--g2p_model_path g2p_model]
G2P_ARGS=()
if [ -n "$G2P_MODEL" ]; then
    G2P_ARGS=(--g2p_model_path "$G2P_MODEL")
fi
mfa align "$PREP_ALIGN_PATH" "$LEXICON_PATH" "$ACOUSTIC_MODEL" "$OUT_MFA_PATH" \
    --clean -j "$NUM_JOBS" "${G2P_ARGS[@]}"

# Step 3: Preprocessing
echo "[3/3] Running preprocess.py..."
conda deactivate
source venv/bin/activate
python preprocessing/preprocess.py "$CONFIG_PATH"

echo "=== Pipeline completed successfully! ==="
