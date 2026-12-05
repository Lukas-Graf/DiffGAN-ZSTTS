""" from https://github.com/keithito/tacotron """

"""
Defines the set of symbols used in text input to the model.

The default is a set of ASCII characters that works well for English or text that has been run through Unidecode. For other data, you can modify _characters. See TRAINING_DATA.md for details. """

try:
    from text import cmudict, pinyin, mfa_german
except ModuleNotFoundError as _e:
    from preprocessing.text import cmudict, pinyin, mfa_german

_pad = "_"
_punctuation = "!'(),.:;? "
_special = "-"
_letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz" # In german add ßäöü
_silences = ["@sp", "@spn", "@sil"]

# Prepend "@" to ARPAbet symbols to ensure uniqueness (some are the same as uppercase letters):
_arpabet = ["@" + s for s in cmudict.valid_symbols]
_pinyin = ["@" + s for s in pinyin.valid_symbols]

# Export all symbols:
symbols = (
    [_pad]
    + list(_special)
    + list(_punctuation)
    + list(_letters)
    + _arpabet
    + _pinyin
    + _silences
)

# German MFA phones (IPA) are appended last so the English IDs stay the same.
# Phones that already exist (e.g. "@b" from pinyin) share their ID.
_n_base_symbols = len(symbols)
symbols += [p for p in ("@" + s for s in mfa_german.valid_symbols) if p not in symbols]

# Vocabulary size per language: English only uses the base IDs, so English models
# (and their checkpoints) keep the smaller embedding/classifier. "multi" = English + German.
_n_symbols = {"en": _n_base_symbols, "de": len(symbols), "multi": len(symbols)}


def n_symbols(language: str) -> int:
    """ Number of symbol IDs the model needs for the language set in preprocess.yaml """
    return _n_symbols[language]
