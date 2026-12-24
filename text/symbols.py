# text/symbols.py
# UNIFIED AND IMPROVED VERSION

"""
IMPROVED: Defines the set of symbols used in text input to the model for multilingual training.
This is the single source of truth for symbols in the project.
Based on `symbols_multilingual_improved.py` with added tone tokens for ghomala_cleaners compatibility.
Updated: 2025-12-20
"""

# Signal de fin de phrase
_pad = '_'
_start = '^'
_end = '$'
_blank = '~'
_unk = '<unk>'

# Punctuation (comprehensive from actual data)
_punctuation = ';:,.!?¡¿—…""''–-'

# ===== TONE TOKENS =====
# Explicit tone tokens produced by ghomala_cleaners
_tone_tokens = ['_L', '_H', '_F', '_R']

# ===== VOWELS & SEMIVOWELS =====
# Base vowels (IPA) - comprehensive
_vowels = 'iyɨʉɯuɪʏʊeøɘəɵoəɛœɜɞʌɔæɐaɑɒ'

# Semivowels
_semivowels = 'wɥj'

# ===== CONSONANTS =====
# Comprehensive consonant set including Ghomala-relevant ones
_consonants = 'bβvdðfp͡ftθszʃʒʂʐçʝcɟkɡqɢχʁħhɦɬɮmnnɳɲŋrɾɽlɭʎ'

# ===== GHOMALA SPECIFIC (from real donnees analysis) =====
# Extended Latin diacritics used DIRECTLY in Ghomala words:
_ghomala_diacritics_full = 'àáâãèéêìîòóôõùúûüēĕėĩīŋŏũūŭǎǐǒǔɔəɛʉ'

# Combining diacritical marks (U+0300-U+030D range)
_combining_marks = '\u0300\u0301\u0302\u0303\u0304\u0305\u0306\u030C\u030D'  # ̀́̂̃̄̅̆̌̍

# ===== FRENCH SPECIFIC =====
_french_accents = 'àâäæçéèêëîïôöùûüœ'

# ===== SPECIAL CHARS FROM DATA =====
_special_chars = ''

# ===== EXPORT ALL SYMBOLS =====
symbols = (
    [_pad, _start, _end, _blank, _unk] +
    list(_punctuation) +
    _tone_tokens +
    list(_vowels) +
    list(_semivowels) +
    list(_consonants) +
    list(_ghomala_diacritics_full) +
    list(_french_accents) +
    list(_combining_marks) +
    list(_special_chars) +
    [' ']
)

# Remove duplicates while preserving order (important for symbol IDs)
symbols = list(dict.fromkeys(symbols))

# ===== CHARACTER TO IPA MAPPING (for reference, not directly used by all cleaners) =====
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
    
    'ē': 'ē', 'ĕ': 'ĕ', 'ė': 'ė',
    'ĩ': 'ĩ', 'ī': 'ī',
    'ŋ': 'ŋ',
    'ŏ': 'ŏ',
    'ũ': 'ũ', 'ū': 'ū', 'ŭ': 'ŭ',
    
    'ǎ': 'ǎ', 'ǐ': 'ǐ', 'ǒ': 'ǒ', 'ǔ': 'ǔ',
    
    'ʉ': 'ʉ', 'ə': 'ə', 'ɛ': 'ɛ', 'ɔ': 'ɔ',
    'ẽ': 'ẽ',
    
    # French accents
    'ë': 'ə', 'ä': 'a', 'ö': 'o',
    'æ': 'ɛ', 'œ': 'ø', 'ç': 's',
    
    '': "'",
}

# Alias for compatibility
char_to_phonemes = char_to_ipa

# ===== SPECIAL SYMBOL IDS =====
try:
    SPACE_ID = symbols.index(" ")
except ValueError:
    SPACE_ID = -1 # Or handle appropriately

try:
    PAD_ID = symbols.index("_")
except ValueError:
    PAD_ID = 0
