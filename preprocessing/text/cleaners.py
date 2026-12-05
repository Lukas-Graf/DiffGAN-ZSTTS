""" from https://github.com/keithito/tacotron """

'''
Cleaners are transformations that run over the input text at both training and eval time.

Cleaners can be selected by passing a comma-delimited list of cleaner names as the "cleaners"
hyperparameter. Some cleaners are English-specific. You'll typically want to use:
  1. "english_cleaners" for English text
  2. "transliteration_cleaners" for non-English text that can be transliterated to ASCII using
     the Unidecode library (https://pypi.python.org/pypi/Unidecode)
  3. "basic_cleaners" if you do not want to transliterate (in this case, you should also update
     the symbols in symbols.py to match your data).
'''


# Regular expression matching whitespace:
import re
from unidecode import unidecode
from .numbers_english import normalize_numbers_en
from .numbers_german import normalize_numbers_de
_whitespace_re = re.compile(r'\s+')

# List of (regular expression, replacement) pairs for abbreviations:
_abbreviations_en = [(re.compile(r'\b%s\b\.?' % re.escape(x[0]), re.IGNORECASE), x[1]) for x in [
    ('mrs', 'misess'),
    ('mr', 'mister'),
    ('dr', 'doctor'),
    ('st', 'saint'),
    ('co', 'company'),
    ('jr', 'junior'),
    ('maj', 'major'),
    ('gen', 'general'),
    ('drs', 'doctors'),
    ('rev', 'reverend'),
    ('lt', 'lieutenant'),
    ('hon', 'honorable'),
    ('sgt', 'sergeant'),
    ('capt', 'captain'),
    ('esq', 'esquire'),
    ('ltd', 'limited'),
    ('col', 'colonel'),
    ('ft', 'fort'),
]]

_abbreviations_de = [(re.compile(r'\b%s\b\.?' % re.escape(x[0]), re.IGNORECASE), x[1]) for x in [
    # Common general abbreviations
    ('bzw', 'beziehungsweise'),
    ('z.b', 'zum beispiel'),
    ('z. b', 'zum beispiel'),
    ('zb', 'zum beispiel'),
    ('usw', 'und so weiter'),
    ('evtl', 'eventuell'),
    ('ca', 'circa'),
    ('c.a', 'circa'),
    ('u.a', 'unter anderem'),
    ('ua', 'unter anderem'),
    ('d.h', 'das heißt'),
    ('dh', 'das heißt'),
    ('vs', 'versus'),
    ('v.a', 'vor allem'),
    ('va', 'vor allem'),
    ('sog', 'sogenannt'),
    ('engl', 'englisch'),
    ('ggf', 'gegebenenfalls'),
    ('inkl', 'inklusive'),
    ('exkl', 'exklusive'),
    ('bzgl', 'bezüglich'),
    ('bspw', 'beispielsweise'),
    
    # Titles & Honorifics
    ('dr', 'doktor'),
    ('prof', 'professor'),
    ('hr', 'herr'),
    ('fr', 'frau'),
    ('st', 'sankt'),
    ('str', 'straße'),
    
    # Time / Calendar
    ('ca', 'circa'),
    ('v.chr', 'vor christus'),
    ('n.chr', 'nach christus'),
    ('jh', 'jahrhundert'),
    ('nr', 'nummer'),
]]

# Units of measurement, only expanded directly after a number
# (otherwise single letters like the initials in "Herr v. H." would be replaced)
_units_de = [(re.compile(r'(?<=\d)\s*%s\b\.?' % re.escape(x[0]), re.IGNORECASE), ' ' + x[1]) for x in [
    ('km/h', 'kilometer pro stunde'),
    ('kmh', 'kilometer pro stunde'),
    ('kg', 'kilogramm'),
    ('mg', 'milligramm'),
    ('g', 'gramm'),
    ('km', 'kilometer'),
    ('cm', 'zentimeter'),
    ('mm', 'millimeter'),
    ('ml', 'milliliter'),
    ('min', 'minuten'),
    ('sec', 'sekunden'),
    ('sek', 'sekunden'),
    ('m', 'meter'),
    ('l', 'liter'),
    ('h', 'stunden'),
]]


def expand_abbreviations(text, language):
    if language == "en":
        for regex, replacement in _abbreviations_en:
            text = re.sub(regex, replacement, text)
    elif language == "de":
        for regex, replacement in _abbreviations_de:
            text = re.sub(regex, replacement, text)
    else:
        raise ValueError(f"{language} not known!")
    return text


def expand_units_de(text):
    for regex, replacement in _units_de:
        text = re.sub(regex, replacement, text)
    return text


def expand_numbers(text, language):
    if language == "en":
        text = normalize_numbers_en(text)
    elif language == "de":
        text = normalize_numbers_de(text)
    else:
        raise ValueError(f"Language {language} not available")
    return text


def lowercase(text):
    return text.lower()


def collapse_whitespace(text):
    return re.sub(_whitespace_re, ' ', text)


def convert_to_ascii(text):
    return unidecode(text)


def basic_cleaners(text):
    '''Basic pipeline that lowercases and collapses whitespace without transliteration.'''
    text = lowercase(text)
    text = collapse_whitespace(text)
    return text


def transliteration_cleaners(text):
    '''Pipeline for non-English text that transliterates to ASCII.'''
    text = convert_to_ascii(text)
    text = lowercase(text)
    text = collapse_whitespace(text)
    return text


def english_cleaners(text):
    '''Pipeline for English text, including number and abbreviation expansion.'''
    text = convert_to_ascii(text)
    text = lowercase(text)
    text = expand_numbers(text, language="en")
    text = expand_abbreviations(text, language="en")
    text = collapse_whitespace(text)
    return text

def german_cleaners(text):
    '''Pipeline for German text, including number and abbreviation expansion.
    No transliteration: umlauts and ß are needed for the german_mfa dictionary.
    Lowercasing comes after the numbers because the euro regex matches "Euro".'''
    text = expand_units_de(text)
    text = expand_numbers(text, language="de")
    text = lowercase(text)
    text = expand_abbreviations(text, language="de")
    text = collapse_whitespace(text)
    return text