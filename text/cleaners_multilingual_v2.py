# text/cleaners_multilingual_v2.py

import re
import os
from phonemizer import phonemize

from text.symbols_multilingual_v2 import symbols, char_to_phonemes

# Mappings from symbol to numeric ID and vice versa
_symbol_to_id = {s: i for i, s in enumerate(symbols)}
_id_to_symbol = {i: s for i, s in enumerate(symbols)}

# --- Text Normalization ---

# Dictionary for Ghomala' number to word conversion
_ghomala_num_map = {
    '0': 'sɔmywə̌', '1': "mu'", '2': 'yápʉ́ɑ̌', '3': 'yátǎǎ', '4': 'yápfʉə',
    '5': 'yátɔ̑', '10': 'ghǎm', '100': 'khə'
}
_digits_re = re.compile(r"(\d+)")

def _normalize_ghomala_numbers(text):
    return _digits_re.sub(lambda m: _ghomala_num_map.get(m.group(0), m.group(0)), text)

def normalize_text(text, language):
    """Applies language-specific text normalization."""
    if language == 'gh':
        text = _normalize_ghomala_numbers(text)
    # Add other normalization rules for French or other languages if needed
    return text

# --- Lexicon & G2P ---

_lexicon = {}
_word_re = re.compile(r"([a-zA-ZÀ-ÿʉəɛɔŋ'-]+)|([,;.:?!\"«»\s])")

def load_lexicon(path):
    """Loads a Ghomala' lexicon from a TSV file."""
    global _lexicon
    if not os.path.exists(path):
        print(f"WARNING: Lexicon file not found at {path}. Ghomala' G2P will entirely rely on fallback.")
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                word = parts[0].lower()
                pronunciation = parts[1].split()
                _lexicon[word] = pronunciation
    print(f"Loaded lexicon with {len(_lexicon)} entries.")

def ghomala_g2p_v2(text):
    """V2: Converts Ghomala' text to a sequence of phonemes using lexicon and improved fallback."""
    phonemes = []
    parts = [p for p in _word_re.split(text) if p]

    for part in parts:
        word_lower = part.lower()
        if word_lower in _lexicon:
            phonemes.extend(_lexicon[word_lower])
        elif _word_re.match(part) and any(c.isalpha() for c in part):
            print(f"WARNING: Word '{part}' not in lexicon. Using character-based fallback.")
            for char in word_lower:
                if char in char_to_phonemes:
                    phonemes.extend(list(char_to_phonemes[char]))
                elif char in _symbol_to_id:
                    phonemes.append(char) # Character is a known symbol (e.g., from latin_alphabet)
        else:
            if part in _symbol_to_id:
                phonemes.append(part)
            
    return phonemes

def french_g2p_v2(text):

    """Converts French text to a sequence of phonemes using phonemizer."""

    phonemes_str = phonemize(text, language='fr-fr', backend='espeak', strip=True, preserve_punctuation=True)

    return phonemes_str.split()



def english_g2p_v2(text):



    """Converts English text to a sequence of phonemes using phonemizer."""



    phonemes_str = phonemize(text, language='en-us', backend='espeak', strip=True, preserve_punctuation=False, with_stress=True)



    return phonemes_str.split()



def multilingual_text_to_sequence_v2(text, language, lexicon_path):

    """V2: Main entry point for converting text to a sequence of symbol IDs."""

    

    # 1. Normalize text (e.g., numbers to words)

    normalized_text = normalize_text(text, language)



    # 2. Convert text to phonemes (G2P)

    if language == 'gh':

        if not _lexicon:

            load_lexicon(lexicon_path)

        phonemes = ghomala_g2p_v2(normalized_text)

    elif language == 'fr':

        phonemes = french_g2p_v2(normalized_text)

    elif language == 'en':

        phonemes = english_g2p_v2(normalized_text)

    else:

        raise ValueError(f"Language '{language}' not supported.")

    # 3. Convert phoneme sequence to symbol IDs
    sequence = []
    for p in phonemes:
        if p in _symbol_to_id:
            sequence.append(_symbol_to_id[p])
        else:
            print(f"ERROR: Phoneme '{p}' from G2P is not in the symbol set. Skipping.")
            
    return sequence
