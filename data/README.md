# Setup

Montreal-Forced-Aligner (MFA) was installed via conda and the durations is extracted into LibriTTS-TextGrid/dev-clean.

### Setup

1. Rename file endings from .normalized.txt to .txt
2. `mfa model download dictionary english_us_arpa`
3. `mfa model download acoustic english_us_arpa`
4. `mfa validate ./GitRepos/Prompt-Driven-ZS-VC/data/LibriTTS/dev-clean english_us_arpa english_us_arpa ./GitRepos/Prompt-Driven-ZS-VC/data/LibriTTS-TextGrid/dev-clean`
5. If you get OOV do:
   - `mfa model download g2p english_us_arpa`
   - `mfa g2p ./GitRepos/Prompt-Driven-ZS-VC/data/oovs_found_english_us_arpa.txt english_us_arpa ./GitRepos/Prompt-Driven-ZS-VC/data/libritts_dev_oov_dict.txt`
6. Combine both dictionaries: `Get-Content "C:\Users\8377\Documents\MFA\pretrained_models\dictionary\english_us_arpa.dict", ".\GitRepos\Prompt-Driven-ZS-VC\data\libritts_dev_oov_dict.txt" | Set-Content ".\GitRepos\Prompt-Driven-ZS-VC\data\combined_dict.txt"`
7. Aligning

`mfa align ./GitRepos/Prompt-Driven-ZS-VC/data/LibriTTS/dev-clean english_us_arpa,./GitRepos/Prompt-Driven-ZS-VC/data/libritts_dev_oov_dict.txt english_us_arpa ./GitRepos/Prompt-Driven-ZS-VC/data/LibriTTS-TextGrid/dev-clean --clean`

`mfa align ./GitRepos/Prompt-Driven-ZS-VC/data/LibriTTS/dev-clean ./GitRepos/Prompt-Driven-ZS-VC/data/combined_dict.txt english_us_arpa ./GitRepos/Prompt-Driven-ZS-VC/data/LibriTTS-TextGrid/dev-clean -j 8 --clean`

### Setup Linux

mfa align data/LibriTTS-Dev-Prep/LibriTTS-PrepAlign data/libritts-lexicon.txt english_us_arpa data/LibriTTS-Dev-Prep/LibriTTS-TextGrid --clean
