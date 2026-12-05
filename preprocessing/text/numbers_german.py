import re
from num2words import num2words

# Remove thousands separators in German format (e.g., 1.000 or 1.000.000)
_thousands_dot_re = re.compile(r"(\d+)\.(\d{3})")
# Match German currency formats (e.g., 10 €, 10€, 12,50 €, 12,50€)
_euros_re = re.compile(r"(\d+(?:,\d+)?)\s*(?:€|Euro)")
# Match German decimal numbers with commas (e.g., 3,14 or 0,5)
_decimal_number_re = re.compile(r"(\d+),(\d+)")
# Match German ordinals with case sensitivity (e.g., "1.", "21.")
_ordinal_re = re.compile(
    r"\b(am|im|vom|zum|zur|dem|den|seit|nach|ab)\s+(\d+)\."  # Dative prepositions
    r"|(\d+)\.(?=\s|[a-zA-ZäöüÄÖÜß]|$)",                   # General ordinal
    re.IGNORECASE
)

# 5. Match plain remaining numbers
_number_re = re.compile(r"\d+")


def _remove_thousands_dots(m):
    return m.group(0).replace(".", "")


def _expand_euros(m):
    match = m.group(1)
    parts = match.split(",")
    
    euros = int(parts[0]) if parts[0] else 0
    cents = int(parts[1]) if len(parts) > 1 and parts[1] else 0
    
    euro_words = num2words(euros, lang="de")
    
    if euros and cents:
        cent_words = num2words(cents, lang="de")
        return f"{euro_words} Euro {cent_words} Cent"
    elif euros:
        return f"{euro_words} Euro"
    elif cents:
        cent_words = num2words(cents, lang="de")
        return f"{cent_words} Cent"
    else:
        return "null Euro"


def _expand_decimal_comma(m):
    whole_part = num2words(int(m.group(1)), lang="de")
    decimal_part = num2words(int(m.group(2)), lang="de")
    return f"{whole_part} Komma {decimal_part}"


def _expand_ordinal(m):
    # Check if a dative preposition was matched (Group 1 & 2)
    if m.group(1) is not None:
        prep = m.group(1)
        num = int(m.group(2))
        ordinal_word = num2words(num, lang="de", to="ordinal")
        # Add 'n' for dative case (e.g., "erste" -> "ersten")
        if ordinal_word.endswith("e"):
            ordinal_word += "n"
        return f"{prep} {ordinal_word}"
    
    # Fallback to general/nominative ordinal (Group 3)
    num = int(m.group(3))
    return num2words(num, lang="de", to="ordinal")


def _expand_number(m):
    num = int(m.group(0))
    return num2words(num, lang="de")


def normalize_numbers_de(text):
    text = re.sub(_thousands_dot_re, _remove_thousands_dots, text)
    text = re.sub(_euros_re, _expand_euros, text)
    text = re.sub(_decimal_number_re, _expand_decimal_comma, text)
    text = re.sub(_ordinal_re, _expand_ordinal, text)
    text = re.sub(_number_re, _expand_number, text)
    return text


if __name__ == "__main__":
    test_sentences = [
        "Am 1. Mai kaufte er 3,5 kg Äpfel.",
        "Das Kostet 12,50 € oder 1.000 Punkte.",
        "Der 1. Platz geht an ihn.",
        "Am 23. April kaufte er 236.000 Äpfel zum Preis von 13€ und 50 Cent."
    ]

    for text in test_sentences:
        print(normalize_numbers_de(text))
