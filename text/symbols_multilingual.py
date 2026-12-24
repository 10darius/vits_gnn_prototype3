# text/symbols_multilingual.py

"""
Defines the set of symbols used in text input to the model for multilingual training.
This set is based on a unified IPA alphabet.
"""

# Signal de fin de phrase
_pad = '_'
_punctuation = ';:,.!?¡¿—…"«»“” '

# Phonèmes de base (IPA) - à compléter avec les phonèmes Ghomala'/Medumba
# Voyelles et semi-voyelles
_vowels = 'iyɨʉɯuɪʏʊeøɘəɵoəɛœɜɞʌɔæɐaɑɒ'
_semivowels = 'wɥj'

# Consonnes
_consonants = 'bβvvdðfpp͡ftθszʃʒʂʐçʝcɟkɡqɢχʁħhɦɬɮsmnɳɲŋrɾɽlɭʎ'

# Phonèmes français spécifiques (liaisons, nasales)
_french_specific = '̃œ̃ɔ̃ɛ̃'

# Symboles pour les tons (exemple)
# T1: Haut, T2: Moyen, T3: Bas, T4: Montant, T5: Descendant
_tones = '¹²³⁴⁵'


# Export all symbols:
symbols = (
    [_pad]
    + list(_punctuation)
    + list(_vowels)
    + list(_semivowels)
    + list(_consonants)
    + list(_french_specific)
    + list(_tones)
)

# Dictionnaire pour mapper les caractères de l'alphabet standard vers l'IPA
# quand aucune règle de prononciation n'est trouvée (fallback)
# Ceci est une approximation grossière !
char_to_ipa = {
    'a': 'a', 'b': 'b', 'c': 'k', 'd': 'd', 'e': 'ə', 'f': 'f', 'g': 'ɡ',
    'h': 'h', 'i': 'i', 'j': 'ʒ', 'k': 'k', 'l': 'l', 'm': 'm', 'n': 'n',
    'o': 'o', 'p': 'p', 'q': 'k', 'r': 'ʁ', 's': 's', 't': 't', 'u': 'y',
    'v': 'v', 'w': 'w', 'x': 'ks', 'y': 'j', 'z': 'z',
    'é': 'e', 'è': 'ɛ', 'ê': 'ɛ', 'à': 'a', 'ù': 'y', 'ç': 's',
    # A compléter avec les caractères Ghomala'
    'ʉ': 'ʉ', 'ə': 'ə', 'ɛ': 'ɛ', 'ɔ': 'ɔ', 'ŋ': 'ŋ'
}

# Special symbol ids
SPACE_ID = symbols.index(" ")
