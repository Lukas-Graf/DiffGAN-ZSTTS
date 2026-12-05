# data/

| Path                    | Content                                                                   |
| ----------------------- | ------------------------------------------------------------------------- |
| `meta/<dataset>/`       | `speakers.json` (speaker → ID) and `stats.json` (pitch/energy statistics) |
| `merge_meta.py`         | merges the meta files of a multilingual `train.yaml` into one meta dir    |
| `check_distribution.py` | utterances, speakers, hours and pitch/energy per source                   |
| `upload_dataset.py`     | uploads a preprocessed dataset to the Hugging Face Hub                    |
| `load_data.py`          | downloads a dataset from a source                                         |

## English lexicon

The English configs expect an MFA dictionary at `data/libritts-lexicon.txt`. It is not in the repo, get it with:

```bash
conda activate aligner
mfa model download dictionary english_us_arpa
cp ~/Documents/MFA/pretrained_models/dictionary/english_us_arpa.dict data/libritts-lexicon.txt
```

German needs no file: `preprocessing-pipeline.sh` downloads `german_mfa` itself.
