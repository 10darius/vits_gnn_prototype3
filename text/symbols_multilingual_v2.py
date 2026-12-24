# text/symbols_multilingual_v2.py

"""
Defines the set of symbols used in text input to the model for multilingual training.
V2: Based on deeper linguistic research for Ghomala'.
"""

# --- Symbol Set Configuration ---

# Signal de fin de phrase
_pad = '_'

# Ponctuation de base, incluant l'apostrophe
_punctuation = ';:,.!?¡¿—…"«»“”\' '

# Alphabet latin de base (pour le fallback des mots inconnus)
_latin_alphabet = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZàÀéÉèÈùÙâÂêÊîÎôÔûÛëËïÏüÜÿŸçÇ'

# --- Phonèmes IPA ---

# Voyelles et semi-voyelles
_vowels = 'iyɨʉɯuɪʏʊeøɘəɵoəɛœɜɞʌɔæɐaɒ'
_semivowels = 'wɥj'

# Consonnes (incluant le coup de glotte)
_consonants = 'bβvvdðfpp͡ftθszʃʒʂʐçʝcɟkɡqɢχʁħhɦɬɮsmnɳɲŋrɾɽlɭʎʔ'

# --- Langues Spécifiques ---

# Phonèmes français (liaisons, nasales)
_french_specific = '̃œ̃ɔ̃ɛ̃'

# Voyelles nasales Ghomala'
_ghomala_nasal_vowels = 'ɐ̃ũɔ̃'

# Symboles pour les tons (conceptuels, alignés avec char_to_phonemes)
_tones = '¹²³⁴⁵'

# Voyelles accentuées Ghomala' (pour la reconnaissance orthographique)
_ghomala_accented_vowels = 'áàāǎâ' # Haut, Bas, Moyen, Montant, Descendant

# Phonèmes anglais spécifiques découverts par espeak
_english_ipa_specific = ['baɪ', 'biː', 'bjˈuːɾi', 'bjˈuːɾifəl', 'blˈæk', 'blˈɑːk', 'blˈɑːks', 'bɪɡˈæn', 'bɪɡˈɪnɪŋ', 'bɹˈɔːt', 'bɹˈɛðɹən', 'bɹˈʌðɚ', 'bˈaɪbəl', 'bˈæsəl', 'bˈæɾɚd', 'bˈɜːθ', 'bˈʊk', 'bˈʊks', 'bˌiːɪŋ', 'bˌɪn', 'bˌʌt', 'bᵻfˌɔːɹ', 'bᵻtwˌiːn', 'dɪskˈɑːɹdᵻd', 'dɪstˈɪŋktli', 'dɪstˈɪŋɡwɪʃəbəl', 'dɪvˈɛləpmənt', 'dɪvˈɛləpt', 'dɪzˈaɪnd', 'dʒˈiː', 'dʒˈækɑːbəs', 'dʒˈɑːn', 'dʒˈɛnsən', 'dʒˈɛnsənz', 'dʒˈɛnɚɹəli', 'dʒˈɜːmən', 'dʒˈɜːməni', 'dʒˈɜːmənz', 'dʒˈɜːɹɪŋ', 'dʒˈʌstli', 'dˈeɪɾᵻd', 'dˈɛθ', 'dˈɪfɚz', 'dˈʊɹɹɪŋ', 'dᵻklˈaɪnd', 'dᵻɡɹˈiː', 'fjˈuː', 'fɔːɹ', 'fɚðə', 'fɚɹə', 'fɹʌm', 'fɹʌmðə', 'fɹˈiːɚ', 'fɹˈæns', 'fɹˈɛntʃ', 'fɹˈɛntʃmɛn', 'fˈaɪn', 'fˈaɪv', 'fˈeɪməs', 'fˈækt', 'fˈæmɪli', 'fˈɑːloʊ', 'fˈɑːloʊd', 'fˈɑːɹ', 'fˈɔːɹhˈʌndɹɪd', 'fˈɔːɹm', 'fˈɔːɹmz', 'fˈɔːɹməl', 'fˈɔːɹməli', 'fˈɔːɹtiːn', 'fˈɔːɹɾitˈuː', 'fˈɜːst', 'fˈɜːðɚ', 'fˈɪfti', 'fˈɪftiːn', 'fˈɪftiːnθ', 'haʊˈɛvɚ', 'hiː', 'hæd', 'hæv', 'hɐz', 'hɪz', 'hˈoʊl', 'hˈænd', 'hˈɛlp', 'hˈɪz', 'hˌuː', 'hˌuːz', 'juːdˈælɹɪk', 'jˈuːs', 'jˈuːzd', 'jˈɛt', 'jˈɪɹ', 'jˈɪɹz', 'klˈoʊsli', 'klˈæsɪks', 'klˈɪɹ', 'kwˈɔːɹɾɚɹ', 'kælˈɪɡɹəfi', 'kæn', 'kəmplˈiːt', 'kəmplˈiːtli', 'kəmpˈoʊzd', 'kəmpˈæɹətˌɪvli', 'kənsˈɜːnd', 'kənsˈɪdɚd', 'kənsˈɪst', 'kəntˈɛmpɚɹˌɛɹiz', 'kɹˈæfts', 'kɹˈæftsmɛn', 'kˈaɪnd', 'kˈeɪs', 'kˈæpɪɾəl', 'kˈæstɪŋ', 'kˈæɹid', 'kˈæɹɪktɚ', 'kˈɔst', 'kˈɔːld', 'kˈɔːɹs', 'kˈɛɹ', 'kˈʌm', 'lə', 'lˈaɪk', 'lˈaɪn', 'lˈaɪnz', 'lˈiːst', 'lˈoʊɚ', 'lˈoʊɚkˈeɪs', 'lˈuːbɛk', 'lˈɔː', 'lˈɛdʒəbəl', 'lˈɛs', 'lˈɛsɚ', 'lˈɛvəl', 'lˈɛɾɚ', 'lˈɛɾɚpɹˌɛs', 'lˈɛɾɚz', 'lˈɛɾɚɹ', 'lˈɜːnɪŋ', 'lˈʊk', 'mɪlˈæn', 'mˈeɪ', 'mˈeɪnts', 'mˈiːnz', 'mˈoʊst', 'mˈuːvəbəl', 'mˈæɾɚɹ', 'mˈɑːdɚn', 'mˈɑːnɐstɚɹi', 'mˈɔːɹ', 'mˈɛni', 'mˈɛntɪlˌɪn', 'mˈɛnɪəv', 'mˈɛnʃən', 'mˈɛnʃənd', 'mˈɛɾəl', 'mˈɪdəl', 'mˈɪsəl', 'mˈɪsəlz', 'mˈʌst', 'mˈʌtʃ', 'mˌeɪkɪŋ', 'nˈaɪn', 'nˈaɪnti', 'nˈaʊ', 'nˈiːplˈʌsˈʌltɹə', 'nˈoʊ', 'nˈoʊmˌɔːɹ', 'nˈoʊɾəbli', 'nˈætʃɚɹəl', 'nˈɛkst', 'nˈɛvɚ', 'nˈɛðɜːləndz', 'nˈɪkələs', 'nˌɑːt', 'nˌɪɹ', 'plˈeɪs', 'plˈɛzæntɚ', 'pɚfˈɛkʃən', 'pɹaɪmˈɛɹᵻli', 'pɹədˈuːst', 'pɹədˈʌkʃənz', 'pɹˈɑːsɛs', 'pɹˈɛdᵻsˌɛsɚz', 'pɹˈɛs', 'pɹˈɛzənt', 'pɹˈɪnsɪpəli', 'pɹˈɪnt', 'pɹˈɪntɚz', 'pɹˈɪntɪŋ', 'pɹˈɪntᵻd', 'pˈeɪdʒ', 'pˈeɪɪŋ', 'pˈiːɾɚ', 'pˈænɑːɹts', 'pˈæsɪŋ', 'pˈæɹɪs', 'pˈɑːɹmə', 'pˈɑːɹt', 'pˈɜːpəs', 'pˈɪktʃɚbˈʊks', 'skˈoʊfɚ', 'skˈoʊfɚɹ', 'skˈɛɹsli', 'splˈɛndɪd', 'spˈaɪki', 'spˈaɪɚz', 'stɹˈæsbɜːɡ', 'stˈʌdi', 'swˈeɪnhaɪm', 'sɚpˈæst', 'sˈaɪd', 'sˈeɪm', 'sˈuːt', 'sˈɔltɚz', 'sˈɔː', 'sˈɛd', 'sˈɛns', 'sˈɛntʃɚɹi', 'sˈɛntʃɚɹiz', 'sˈɛvənti', 'sˈɛɾɪŋ', 'sˈɜːʔn̩li', 'sˈɪksti', 'sˈɪkstiːnθ', 'sˈɪmplɚ', 'sˈɪmpəl', 'sˈɪmɪlɚ', 'sˈɪmɪlɚɹ', 'sˈɪns', 'sˈɪɾi', 'sˈɪɾiz', 'sˈʌmwʌt', 'sˌæɾɪsfˈæktɚɹəli', 'sˌʌbɪˈɑːkoʊ', 'sˌʌm', 'taɪpˈɑːɡɹəfi', 'twˈɛlfθ', 'twˈɛnti', 'tə', 'təɡˌɛðɚ', 'tɹænsˈɪʃən', 'tɹænsˈɪʃənəl', 'tɹˈuː', 'tʃaɪnˈiːz', 'tˈaɪm', 'tˈaɪp', 'tˈaɪps', 'tˈuː', 'tˈɛknɪkəl', 'tˈɜːnd', 'tˈʊk', 'vˈɛnɪs', 'vˈɛɹi', 'vˈɪndɪlˌɪn', 'vᵻnˈiːʃən', 'wiː', 'wɛn', 'wɜː', 'wɪð', 'wɪððə', 'wɪððɪ', 'wɪðˌaʊt', 'wʌtˈɛvɚ', 'wʌz', 'wʌzɐ', 'wˈeɪ', 'wˈɜːk', 'wˈɜːkmɛn', 'wˈɜːks', 'wˈɜːkɪŋ', 'wˈɜːði', 'wˈɜːθ', 'wˈʊd', 'wˈʊdkʌɾɚz', 'wˈʌn', 'wˌaɪl', 'wˌɪtʃ', 'wˌʌnz', 'zˈaɪnɚɹ', 'ænd', 'æt', 'æz', 'æɾ', 'æɾə', 'ðeɪ', 'ðiːz', 'ðoʊz', 'ðæt', 'ðætðə', 'ðɐn', 'ðə', 'ðɛmsˈɛlvz', 'ðɛɹ', 'ðɪ', 'ðɪs', 'ðˈɛn', 'ðˈɛɹfɔːɹ', 'ðˌoʊ', 'ðˌɐɾɪt', 'ðˌɛm', 'ɐ', 'ɐbˌaʊt', 'ɐfˈɔːɹsɛd', 'ɐn', 'ɐsˈoʊsɪˌeɪts', 'ɐtˈɛnʃən', 'ɑːɹ', 'ɑːɹtˈɪstɪkli', 'ɔnðə', 'ɔːlðˈoʊ', 'ɔːɹ', 'əbtˈeɪnd', 'əpˈɪniən', 'əv', 'əvə', 'ɚɹˈeɪndʒmənt', 'ɛksɪbˈɪʃən', 'ɛksˈiːdɪŋli', 'ɛksˈɛpt', 'ɛnθˈuːziˌæzəm', 'ɛtsˈɛtɹə', 'ɛŋɡɹˈeɪvd', 'ɛɡzˈækt', 'ɛɡzˈæmpəl', 'ɡjˈuːtənbˌɜːɡ', 'ɡlˈɔːɹiz', 'ɡɹˈeɪt', 'ɡɹˈeɪɾɚ', 'ɡˈoʊ', 'ɡˈɑːθɪk', 'ɡˈʌnθɚ', 'ɪf', 'ɪmpɹˈɛʃənz', 'ɪmpˈɔːɹtəns', 'ɪmˈiːdɪət', 'ɪn', 'ɪntˈɛndᵻd', 'ɪnvˈɛntᵻd', 'ɪnvˈɛnʃən', 'ɪnðə', 'ɪnðɪ', 'ɪspˈɛʃəli', 'ɪt', 'ɪts', 'ɪtˈæliən', 'ɪz', 'ɪŋkˈɜːd', 'ɪɾ', 'ɹˈaɪɾɪŋ', 'ɹˈaʊndɚ', 'ɹˈiːd', 'ɹˈiːzənəbəl', 'ɹˈoʊm', 'ɹˈoʊmən', 'ɹˈuːbɪəs', 'ɹˈuːʒ', 'ɹˈæðɚ', 'ɹˈɛɡjʊlɚ', 'ɹˈɪʔn̩', 'ɹˌɛpɹᵻzˈɛntətˌɪvz', 'ɹˌɛpɹᵻzˈɛntᵻd', 'ɹᵻdʒˈɛktɪŋ', 'ɹᵻlˈiːf', 'ɹᵻstˈɔːɹd', 'ɹᵻvˈaɪvd', 'ɹᵻɡˈɑːɹdz', 'ʃˈeɪplinəs', 'ʃˌʊd', 'ʌnɐfˈɛktᵻdli', 'ʌv', 'ʌvwˈɪtʃ', 'ʌvðə', 'ʌvðɪ', 'ʒˈæk', 'ˈaɪ', 'ˈaʊt', 'ˈeɪdʒ', 'ˈeɪdʒᵻz', 'ˈeɪmz', 'ˈeɪntʃənt', 'ˈeɪt', 'ˈeɪɾiz', 'ˈiː', 'ˈiːvən', 'ˈiːziɚ', 'ˈiːɡɚɹ', 'ˈoʊnli', 'ˈædmᵻɹəbli', 'ˈæftɚ', 'ˈæktʃuːəl', 'ˈæktʃuːəli', 'ˈɑːkjʊpˌaɪd', 'ˈɑːɹt', 'ˈɑːɹts', 'ˈɔfən', 'ˈɔːl', 'ˈɔːldəs', 'ˈɔːlsoʊ', 'ˈɔːlweɪz', 'ˈɔːɡsbɜːɡ', 'ˈɛksələns', 'ˈɛndᵻd', 'ˈɛpɑːk', 'ˈɜːli', 'ˈɜːlɪɪst', 'ˈɪmᵻtˌeɪts', 'ˈɪnfluːəns', 'ˈɪɾəli', 'ˈʌlm', 'ˈʌðɚ', 'ˈʌɡli', 'ˌaʊɚ', 'ˌɑːpɚɹˈeɪʃənz', 'ˌɔn', 'ˌɛmˌɛsˈɛs', 'ˌɛni', 'ˌɪmɪtˈeɪʃən', 'ˌɪndˈiːd', 'ˌʌndɚ', 'ˌʌndɚstˈʊd', 'θiːəlˈɑːdʒɪkəl', 'θɹuː', 'θɹˈiː', 'θˈaʊzənd', 'ᵻdˈɪʃənz', 'ᵻklˌiːzɪˈæstɪkəl', 'ᵻlˈɛvənθ']

# --- Assemblage Final ---

# Export all symbols:
symbols = (
    [_pad]
    + list(_punctuation)
    + list(_latin_alphabet)
    + list(_vowels)
    + list(_semivowels)
    + list(_consonants)
    + list(_french_specific)
    + list(_ghomala_nasal_vowels)
    + list(_ghomala_accented_vowels)
    + list(_tones)
    + _english_ipa_specific
)

# Dictionnaire pour mapper les caractères vers une séquence de phonèmes
# lors du fallback. C'est une approximation grossière.
char_to_phonemes = {
    # Latin
    'a': 'a', 'b': 'b', 'c': 'k', 'd': 'd', 'e': 'ə', 'f': 'f', 'g': 'ɡ',
    'h': 'h', 'i': 'i', 'j': 'ʒ', 'k': 'k', 'l': 'l', 'm': 'm', 'n': 'n',
    'o': 'o', 'p': 'p', 'q': 'k', 'r': 'ʁ', 's': 's', 't': 't', 'u': 'y',
    'v': 'v', 'w': 'w', 'x': 'ks', 'y': 'j', 'z': 'z',
    # Ponctuation
    "'": "", # L'apostrophe est souvent élidée en phonétique
    # Ghomala' (approximations)
    'ʉ': 'ʉ', 'ə': 'ə', 'ɛ': 'ɛ', 'ɔ': 'ɔ', 'ŋ': 'ŋ', 'ʔ': 'ʔ',
    'á': 'a¹', 'à': 'a³', 'ā': 'a²', 'ǎ': 'a⁴', 'â': 'a⁵' # Exemple avec des tons
}


# Special symbol ids
SPACE_ID = symbols.index(" ")
