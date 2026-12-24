""" Multilingual Cleaners for VITS """

import re
from unidecode import unidecode
# from phonemizer import phonemize # Removed due to incompatibility issues
import unicodedata # Added for tone handling
from text.english import normalize_numbers
import subprocess # Added for direct espeak-ng call
import os # Added for path handling


# Define eSpeak-ng executable path (hardcoded for Windows, as before)
ESPEAK_NG_EXE = os.path.join(r"C:\Program Files\eSpeak NG", "espeak-ng.exe")
if not os.path.exists(ESPEAK_NG_EXE):
    print(f"FATAL ERROR: espeak-ng.exe not found at {ESPEAK_NG_EXE}")
    print("Please ensure espeak-ng is correctly installed at this path.")
    # Set to None so other functions can fallback
    ESPEAK_NG_EXE = None 

# --- Helper function to call espeak-ng directly ---
def _call_espeak_ng_phonemize_text(text_to_phonemize, language_code):
    """
    Calls espeak-ng directly to phonemize a single string of text.
    Returns a single phonemized string.
    """
    if ESPEAK_NG_EXE is None:
        print(f"WARNING: espeak-ng not found, falling back to grapheme split for '{text_to_phonemize}' ({language_code})")
        return ' '.join(list(text_to_phonemize)) # Fallback to grapheme split

    try:
        command = [
            ESPEAK_NG_EXE,
            '-q',
            '-v', language_code, # e.g., 'fr', 'en-us'
            '--ipa=3', # Output IPA with stress marks removed, common for phonemizer
            text_to_phonemize
        ]
        
        result = subprocess.run(
            command, 
            capture_output=True, 
            text=True, 
            check=True,
            encoding='utf-8'
        )
        phonemes_raw = result.stdout.strip()
        # Clean up espeak-ng output. Remove / and ' (stress), replace _ with nothing.
        # Then replace multiple spaces with single space.
        phonemes_cleaned = phonemes_raw.replace('/', '').replace("'", '').replace('_', '').strip()
        phonemes_cleaned = re.sub(r'\s+', ' ', phonemes_cleaned) # Collapse whitespace
        return phonemes_cleaned
        
    except subprocess.CalledProcessError as e:
        print(f"WARNING: espeak-ng call failed for text '{text_to_phonemize}' ({language_code}): {e.stderr.strip()}")
        return ' '.join(list(text_to_phonemize)) # Fallback to grapheme split on error
    except Exception as e:
        print(f"WARNING: Unexpected error during espeak-ng call for text '{text_to_phonemize}' ({language_code}): {e}")
        return ' '.join(list(text_to_phonemize)) # Fallback to grapheme split on error


# Regular expression matching whitespace:
_whitespace_re = re.compile(r'\s+')

# List of (regular expression, replacement) pairs for abbreviations:
_abbreviations = [(re.compile('\\b%s\\.' % x[0], re.IGNORECASE), x[1]) for x in [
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


def expand_abbreviations(text):
  for regex, replacement in _abbreviations:
    text = re.sub(regex, replacement, text)
  return text


def expand_numbers(text):
  return normalize_numbers(text)


def lowercase(text):
  return text.lower()

def collapse_whitespace(text):
  return re.sub(_whitespace_re, ' ', text)

def convert_to_ascii(text):
  return unidecode(text)

def basic_cleaners(text, lang_id=None): # Added lang_id for consistent signature
  '''Basic pipeline that lowercases and collapses whitespace without transliteration.'''
  text = lowercase(text)
  text = collapse_whitespace(text)
  return text


def transliteration_cleaners(text, lang_id=None): # Added lang_id for consistent signature
  '''Pipeline for non-English text that transliterates to ASCII.'''
  text = convert_to_ascii(text)
  text = lowercase(text)
  text = collapse_whitespace(text)
  return text

def chinese_cleaners(text, lang_id=None): # Added lang_id for consistent signature
  from text.mandarin import chinese_to_ipa
  text = chinese_to_ipa(text)
  text = re.sub(r'\s+$', '', text)
  text = re.sub(r'([^\,\!\?\-\…~])$', r'\1.', text)
  return text

def english_cleaners(text, lang_id=None): # Added lang_id for consistent signature
  '''Pipeline for English text, including abbreviation expansion and phonemization.'''
  text = convert_to_ascii(text)
  text = lowercase(text)
  text = expand_abbreviations(text)
  # Use custom espeak-ng wrapper
  phonemes = _call_espeak_ng_phonemize_text(text, language_code='en-us')
  phonemes = collapse_whitespace(phonemes)
  return phonemes


def english_cleaners2(text, lang_id=None): # Added lang_id for consistent signature
  '''Pipeline for English text, including abbreviation expansion. + punctuation + stress'''
  text = convert_to_ascii(text)
  text = lowercase(text)
  text = expand_abbreviations(text)
  # Use custom espeak-ng wrapper
  # We use --ipa=3 which strips stress, so with_stress=True is effectively ignored here
  phonemes = _call_espeak_ng_phonemize_text(text, language_code='en-us') 
  phonemes = collapse_whitespace(phonemes)
  return phonemes

def english_cleaners3(text, lang_id=None): # Added lang_id for consistent signature
  from text.english import english_to_ipa2
  text = english_to_ipa2(text)
  text = re.sub(r'\s+$', '', text)
  text = re.sub(r'([^\,\!\?\-\…~])$', r'\1.', text)
  return text

def engnese_cleaners(text, lang_id=None): # Added lang_id for consistent signature
  from text.mandarin import chinese_to_ipa
  # from text.english import english_to_ipa2 # Deprecated, use english_cleaners
  text = re.sub(r'\[ZH\](.*?)\[ZH\]',
                lambda x: chinese_to_ipa(x.group(1))+' ', text)
  # Dispatch to english_cleaners directly for [EN] sections
  text = re.sub(r'\[EN\](.*?)\[EN\]',
                lambda x: english_cleaners(x.group(1), lang_id="en")+' ', text) # Use english_cleaners here
  text = re.sub(r'\s+$', '', text)
  text = re.sub(r'([^\,\!\?\-\…~])$', r'\1.', text)
  return text

def engnese_cleaners2(text, lang_id=None): # Added lang_id for consistent signature
  from text.mandarin import chinese_to_ipa
  text = re.sub(r'\[ZH\](.*?)\[ZH\]',
                lambda x: chinese_to_ipa(x.group(1))+' ', text)
  # Dispatch to english_cleaners2 directly for [EN] sections
  text = re.sub(r'\[EN\](.*?)\[EN\]',
                lambda x: english_cleaners2(x.group(1), lang_id="en")+' ', text) # Use english_cleaners2 here
  text = re.sub(r'\s+$', '', text)
  text = re.sub(r'([^\,\!\?\-\…~])$', r'\1.', text)
  return text


def normalize_unicode(text):
    """
    Normalisation Unicode robuste :
    Convertit tout en forme composée (NFC), *sans retirer les accents combinants*.
    Ceci est crucial pour les langues à tons où les accents portent une information linguistique.
    """
    # Normalisation en NFC (lettres précomposées)
    text = unicodedata.normalize("NFC", text)
    # Ne retire PAS les caractères combinants, afin de préserver les tons.
    return text
  
def french_cleaners(text, lang_id=None): # Added lang_id for consistent signature
  # Normalisation Unicode
  text = normalize_unicode(text)

  # Use custom espeak-ng wrapper
  phonemes = _call_espeak_ng_phonemize_text(text, language_code='fr')

  phonemes = collapse_whitespace(phonemes)
  return phonemes
  

##########################################
# ------------ GHOMALA\' ------------------
##########################################

# --- Ghomala Number Expansion ---
_ghomala_numbers_map = {
    0: "sɔmywə̌", 1: "mu’", 2: "pʉ́ɑ̌", 3: "tǎǎ", 4: "pfʉə",
    5: "tɔ̑", 6: "tɔkɔ̌", 7: "sɔmbʉ́ɑ̌", 8: "hɔ̌m", 9: "vʉ’ʉ́",
    10: "ghǎm", 11: "shwâmu’", 12: "shwop pʉ́ɑ̌’", 13: "shwop tǎǎ",
    14: "shwop pfʉə", 15: "shwop tɔ̑", 16: "shwop ntɔkɔ́",
    17: "shwop sɔmbʉ́ɑ", 18: "shwop hɔ̌m", 19: "shwop vʉ’ʉ́",
    20: "ghǎm m’bʉ́ɑ̌", 30: "ghǎm tǎǎ", 40: "mghǎp’pfʉə́",
    50: "ghǎm tɔ̑", 60: "ghǎm ntɔkɔ́", 70: "ghǎm sɔm",
    80: "mghǎm hɔ̌m", 90: "ghǎm vʉ’ʉ́", 100: "khə"
}

def _expand_ghomala_numbers(match):
    num_str = match.group(1)
    num = int(num_str)
    if num in _ghomala_numbers_map:
        return _ghomala_numbers_map[num]
    # For now, return numbers not in the map as is.
    return num_str

def expand_ghomala_numbers(text):
    # Use word boundaries (\b) to avoid replacing numbers within words
    return re.sub(r'\b(\d+)\b', _expand_ghomala_numbers, text)

# Dictionnaire des tons connus pour le ghomala.
# Les caractères combinants seront remplacés par des tokens explicites.
TON_MAP = {
    "\u0300": "_L",   # COMBINING GRAVE ACCENT (Ton bas)
    "\u0301": "_H",   # COMBINING ACUTE ACCENT (Ton haut)
    "\u0302": "_F",   # COMBINING CIRCUMFLEX ACCENT (Ton descendant)
    "\u030C": "_R",   # COMBINING CARON (Ton montant)
    "\u0304": "_M"    # COMBINING MACRON (Ton moyen)
    # On peut en ajouter d'autres au besoin
}

def ghomala_cleaners(text, lang_id=None): # Added lang_id for consistent signature
    """
    Pipeline de nettoyage robuste pour le Ghomala.
    - Étape 1: Expansion des nombres en Ghomala
    - Étape 2: Normalisation Unicode en NFKD pour décomposer (ex: 'é' -> 'e' + '´')
    - Étape 3: Normalisation de la ponctuation pour la cohérence
    - Étape 4: Remplacement des tons connus par des tokens explicites (ex: _H, _L).
    - Étape 5: Nettoyage final
    """
    # Étape 1: Expansion des nombres en Ghomala
    text = expand_ghomala_numbers(text)
    
    # Étape 2: Normalisation Unicode en NFKD pour décomposer (ex: 'é' -> 'e' + '´')
    text = unicodedata.normalize("NFKD", text)

    # Étape 3: Normalisation de la ponctuation pour la cohérence
    text = text.replace('\u2019', "'")  # Apostrophe typographique
    text = text.replace('–', '-')       # Tiret demi-cadratin
    text = text.replace('—', '-')       # Tiret cadratin

    processed_text = ""
    i = 0
    while i < len(text):
        char = text[i]
        
        # Si le caractère n'est pas un caractère de base (ex: c'est une marque seule),
        # on l'ajoute directement. C'est un cas rare mais assure la robustesse.
        if unicodedata.category(char) != 'Mn':
            base_char = char
            
            # On regarde les caractères suivants pour trouver toutes ses marques combinantes
            j = i + 1
            marks_string = ""
            while j < len(text) and unicodedata.category(text[j]) == 'Mn':
                marks_string += text[j]
                j += 1
            
            known_tone_tokens = []
            unknown_marks = ""

            # On trie les marques trouvées : celles qu'on connaît (tons) et les autres (fallback)
            for mark in marks_string:
                if mark in TON_MAP:
                    known_tone_tokens.append(TON_MAP[mark])
                else:
                    # Fallback : cette marque est inconnue, on la conserve
                    unknown_marks += mark
            
            # On reconstruit le caractère de base avec ses marques inconnues
            # La normalisation NFC re-compose 'e' + '`' en 'è' si possible
            reconstructed_char = unicodedata.normalize("NFC", base_char + unknown_marks)
            
            # On ajoute le caractère reconstruit et les tokens pour les tons connus
            processed_text += reconstructed_char + "".join(known_tone_tokens)
            
            # On avance l'index principal au-delà des caractères déjà traités
            i = j
        else:
            # Si on tombe sur une marque combinante seule, on la conserve (fallback)
            processed_text += char
            i += 1
            
    # Étape 4: Nettoyage final
    text = processed_text
    text = lowercase(text)
    text = collapse_whitespace(text)
    
    return text

# The original multilingual_cleaners_v2 dispatches based on [LANG] tags.
# In the new multilingual setup, lang_id is passed directly.
# This cleaner can be simplified or used as a final fallback after language-specific dispatching.
def multilingual_cleaners_v2(text, lang_id=None): # Added lang_id for consistent signature
  # This cleaner should now assume the text is already pre-cleaned by a language-specific cleaner
  # that handles tags or dispatching. It primarily handles final whitespace and punctuation if needed.
  text = re.sub(r'\s+$', '', text)
  text = re.sub(r'([^\,\!\?\-\…~])$', r'\1.', text) # Add punctuation if missing
  return text


if __name__=="__main__":
  # Ensure espeak-ng path is set for local testing
  # os.environ["ESPEAK_PATH"] = r"C:\Program Files\eSpeak NG" # Uncomment for local testing
  print("Testing cleaners_multilingual.py with espeak-ng backend:")
  
  # Test French
  test_text_fr = "Bonjour le monde, c'est un test 123."
  cleaned_fr = french_cleaners(test_text_fr, lang_id="fr")
  print(f"FR Original: '{test_text_fr}'")
  print(f"FR Cleaned (phonemes): '{cleaned_fr}'")

  # Test English
  test_text_en = "Hello world, this is a test 123."
  cleaned_en = english_cleaners(test_text_en, lang_id="en")
  print(f"EN Original: '{test_text_en}'")
  print(f"EN Cleaned (phonemes): '{cleaned_en}'")

  # Test Ghomala
  test_text_ghomala = "Mǔ yəŋgaə́ wə́ zhyə̂ shwə é. 123"
  cleaned_ghomala = ghomala_cleaners(test_text_ghomala, lang_id="gh")
  print(f"GH Original: '{test_text_ghomala}'")
  print(f"GH Cleaned (text with tone tokens): '{cleaned_ghomala}'")

  # Test multilingual_cleaners_v2 (should be simpler now)
  test_multilingual_text = "Ceci est un test."
  cleaned_multilingual = multilingual_cleaners_v2(test_multilingual_text, lang_id="fr")
  print(f"Multi Original: '{test_multilingual_text}'")
  print(f"Multi Cleaned: '{cleaned_multilingual}'")