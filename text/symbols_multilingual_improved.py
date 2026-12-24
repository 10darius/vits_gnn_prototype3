# text/symbols_multilingual_improved.py

"""
IMPROVED: Defines the set of symbols used in text input to the model for multilingual training.
Complete IPA + Ghomala diacritics + French accents.
Updated: 2025-12-07 - Complete Ghomala symbol set from donnees/ghomala-2025-11-26-18_34_57.csv
All 73 unique characters from actual Ghomala data included.
"""

# Signal de fin de phrase
_pad = '_'
_start = '^'
_end = '$'
_blank = '~'

# Punctuation (comprehensive from actual data)
_punctuation = ';:,.!?¡¿—…"«»""\'–-'

# ===== VOWELS & SEMIVOWELS =====
# Base vowels (IPA) - comprehensive
_vowels = 'iyɨʉɯuɪʏʊeøɘəɵoəɛœɜɞʌɔæɐaɑɒ'

# Semivowels
_semivowels = 'wɥj'

# ===== CONSONANTS =====
# Comprehensive consonant set including Ghomala-relevant ones
_consonants = 'bβvdðfp͡ftθszʃʒʂʐçʝcɟkɡqɢχʁħhɦɬɮmnnɳɲŋrɾɽlɭʎ'

# ===== GHOMALA SPECIFIC (from real donnees analysis) =====
# Base ASCII characters used in Ghomala words
_ghomala_base = 'bdfghjklmnprstvwyz'

# Extended Latin diacritics used DIRECTLY in Ghomala words:
# ALL 40 unique base letters + diacritics from the real dataset
# àáâãèéêìîòóôõùúûüēĕėĩīŋŏũūŭǎǐǒǔɔəɛʉ
_ghomala_diacritics_full = 'àáâãèéêìîòóôõùúûüēĕėĩīŋŏũūŭǎǐǒǔɔəɛʉ'

# Combining diacritical marks (U+0300-U+030D range)
# These are applied on top of base characters
_combining_marks = '\u0300\u0301\u0302\u0303\u0304\u0305\u0306\u030C\u030D'  # ̀́̂̃̄̅̆̌̍

# ===== FRENCH SPECIFIC =====
_french_accents = 'àâäæçéèêëîïôöùûüœ'

# ===== SPECIAL CHARS FROM DATA =====
# Right single quotation mark (U+2019)
_special_chars = '''

# ===== EXPORT ALL SYMBOLS =====
symbols = (
    [_pad, _start, _end, _blank] +
    list(_punctuation) +
    list(_vowels) +
    list(_semivowels) +
    list(_consonants) +
    list(_ghomala_diacritics_full) +
    list(_french_accents) +
    list(_combining_marks) +
    list(_special_chars) +
    [' ']  # Space must be explicit
)

# Remove duplicates while preserving order (important for symbol IDs)
symbols = list(dict.fromkeys(symbols))

print(f"[IMPROVED SYMBOLS] Total unique symbols: {len(symbols)}")
print(f"Ghomala-specific: {len(_ghomala_diacritics_full)} diacritics")
print(f"Combining marks: {len(_combining_marks)}")
print(f"Sample symbols: {symbols[:20]}")

# ===== CHARACTER TO IPA MAPPING =====
# Complete mapping with ALL Ghomala characters from real donnees
char_to_ipa = {
    # ASCII base letters
    'a': 'a', 'b': 'b', 'c': 'k', 'd': 'd', 'e': 'ə', 'f': 'f', 'g': 'ɡ',
    'h': 'h', 'i': 'i', 'j': 'ʒ', 'k': 'k', 'l': 'l', 'm': 'm', 'n': 'n',
    'o': 'o', 'p': 'p', 'q': 'k', 'r': 'ʁ', 's': 's', 't': 't', 'u': 'y',
    'v': 'v', 'w': 'w', 'x': 'ks', 'y': 'j', 'z': 'z',
    
    # Accented Latin from Ghomala real data
    'à': 'à', 'á': 'á', 'â': 'â', 'ã': 'ã',
    'è': 'è', 'é': 'é', 'ê': 'ê',
    'ì': 'ì', 'î': 'î',
    'ò': 'ò', 'ó': 'ó', 'ô': 'ô', 'õ': 'õ',
    'ù': 'ù', 'ú': 'ú', 'û': 'û', 'ü': 'ü',
    
    # Macron and breve variants (Ghomala)
    'ē': 'ē', 'ĕ': 'ĕ', 'ė': 'ė',
    'ĩ': 'ĩ', 'ī': 'ī',
    'ŋ': 'ŋ',  # CRITICAL for Ghomala nasal
    'ŏ': 'ŏ',
    'ũ': 'ũ', 'ū': 'ū', 'ŭ': 'ŭ',
    
    # Caron variants (combining tone-like marks)
    'ǎ': 'ǎ', 'ǐ': 'ǐ', 'ǒ': 'ǒ', 'ǔ': 'ǔ',
    
    # IPA phonemes (already present in diacritics)
    'ʉ': 'ʉ', 'ə': 'ə', 'ɛ': 'ɛ', 'ɔ': 'ɔ',
    'ẽ': 'ẽ',  # Nasalized e (precomposed)
    
    # French accents (for cross-language support)
    'ë': 'ə', 'ä': 'a', 'ö': 'o',
    'æ': 'ɛ', 'œ': 'ø', 'ç': 's',
    
    # Special
    ''': "'",      # Right single quotation mark
    'α': 'a',      # Greek alpha (rare in data)
}

# Alias for compatibility
char_to_phonemes = char_to_ipa

# ===== SPECIAL SYMBOL IDS =====
try:
    SPACE_ID = symbols.index(" ")
except ValueError:
    SPACE_ID = 0

try:
    PAD_ID = symbols.index("_")
except ValueError:
    PAD_ID = 0

try:
    START_ID = symbols.index("^")
except ValueError:
    START_ID = 1

try:
    END_ID = symbols.index("$")
except ValueError:
    END_ID = 2
