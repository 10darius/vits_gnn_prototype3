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

import re
from unidecode import unidecode
from phonemizer import phonemize
import unicodedata # Added for tone handling
from text.english import normalize_numbers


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

def chinese_cleaners(text):
  from text.mandarin import chinese_to_ipa
  text = chinese_to_ipa(text)
  text = re.sub(r'\s+$', '', text)
  text = re.sub(r'([^\,\!\?\-\…~])$', r'\1.', text)
  return text

def english_cleaners(text):
  '''Pipeline for English text, including abbreviation expansion.'''
  text = convert_to_ascii(text)
  text = lowercase(text)
  text = expand_abbreviations(text)
  phonemes = phonemize(text, language='en-us', backend='espeak', strip=True)
  phonemes = collapse_whitespace(phonemes)
  return phonemes


def english_cleaners2(text):
  '''Pipeline for English text, including abbreviation expansion. + punctuation + stress'''
  text = convert_to_ascii(text)
  text = lowercase(text)
  text = expand_abbreviations(text)
  phonemes = phonemize(text, language='en-us', backend='espeak', strip=True, preserve_punctuation=True, with_stress=True)
  phonemes = collapse_whitespace(phonemes)
  return phonemes

def english_cleaners3(text):
  from text.english import english_to_ipa2
  text = english_to_ipa2(text)
  text = re.sub(r'\s+$', '', text)
  text = re.sub(r'([^\,\!\?\-\…~])$', r'\1.', text)
  return text

def engnese_cleaners(text):
  from text.mandarin import chinese_to_ipa
  from text.english import english_to_ipa2
  text = re.sub(r'\[ZH\](.*?\[ZH\]', 
                lambda x: chinese_to_ipa(x.group(1))+' ', text)
  text = re.sub(r'\[EN\](.*?\[EN\]', 
                lambda x: english_to_ipa2(x.group(1))+' ', text)
  text = re.sub(r'\s+$', '', text)
  text = re.sub(r'([^\,\!\?\-\…~])$', r'\1.', text)
  return text

def engnese_cleaners2(text):
  from text.mandarin import chinese_to_ipa
  # from text.english import english_to_ipa2
  text = re.sub(r'\[ZH\](.*?\[ZH\]', 
                lambda x: chinese_to_ipa(x.group(1))+' ', text)
  text = re.sub(r'\[EN\](.*?\[EN\]', 
                lambda x: english_cleaners2(x.group(1))+' ', text)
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
  
def french_cleaners(text):

  # Normalisation Unicode
  text = normalize_unicode(text)

  # Phonémisation
  phonemes = phonemize(text, language='fr-fr', backend='espeak', strip=True, with_stress=False)

  phonemes = collapse_whitespace(phonemes)
  return phonemes
  

##########################################
# ------------ GHOMALA\\' ------------------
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
    return re.sub(r'\\b(\d+)\\b', _expand_ghomala_numbers, text)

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

def ghomala_cleaners(text): # Removed lang_id
    """
    Pipeline de nettoyage robuste pour le Ghomala.
    - Normalise l'Unicode en NFKD pour séparer les caractères de base et les accents.
    - Gère la ponctuation de manière cohérente.
    - Remplace les tons connus par des tokens explicites (ex: _H, _L).
    - Conserve les accents/marques combinantes inconnus (fallback).
    - Nettoie les espaces et met en minuscules.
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

def ghomala_only_cleaners(text):
  '''Pipeline for Ghomala text only, without tags.'''
  text = ghomala_cleaners(text)
  text = re.sub(r'\s+$', '', text)
  text = re.sub(r'([^\,\!\?\-\…~])$', r'\1.', text)
  return text

def multilingual_cleaners_v2(text):
  # Cleaners for French and Ghomala, dispatched by language tags
  text = re.sub(r'\[FR\](.*?\[FR\]', 
                lambda x: french_cleaners(x.group(1))+' ', text)
  text = re.sub(r'\[GH\](.*?\[GH\]', 
                lambda x: ghomala_cleaners(x.group(1))+' ', text)
  text = re.sub(r'\s+$', '', text)
  text = re.sub(r'([^\,\!\?\-\…~])$', r'\1.', text) # Add punctuation if missing
  return text

if __name__=="__main__":
  print("Conversion example for Ghomala:")
  test_text_ghomala = "Mǔ yəŋgaə́ wə́ zhyə̂ shwə é." # Example text with precomposed and combining accents
  print(f"Original: {test_text_ghomala}")
  # Test with combining characters for robustness
  test_text_ghomala_combining = "Mu\u030C y\u0259\u014Bga\u0259\u0301 w\u0259\u0301 zhy\u0259\u0302 shw\u0259 \u00e9."
  print(f"Original (combining): {test_text_ghomala_combining}")

  cleaned_ghomala_text = ghomala_cleaners(test_text_ghomala)
  print(f"Cleaned: {cleaned_ghomala_text}")

  cleaned_ghomala_text_combining = ghomala_cleaners(test_text_ghomala_combining)
  print(f"Cleaned (combining): {cleaned_ghomala_text_combining}")

  print("\nConversion example for French:")
  print("转换前：你好啊我的朋友hellow my friend")
  # print("转换后："+english_cleaners2("你好啊我的朋友hellow my friend"))
  print("转换后："+engnese_cleaners2("[ZH]你好啊我的朋友[ZH][EN]hellow my friend[EN]"))
