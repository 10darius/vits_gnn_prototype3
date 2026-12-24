""" Multilingual text processing module for VITS """

import text.cleaners as cleaners # Changed import to use existing cleaners.py
from text.symbols import symbols # Import symbols from the original symbols file

# Mappings from symbol to numeric ID and vice versa:
_symbol_to_id = {s: i for i, s in enumerate(symbols)}
_id_to_symbol = {i: s for i, s in enumerate(symbols)}

# Map language IDs to their specific cleaner functions from text.cleaners
_lang_to_specific_cleaner_map = {
    "fr": cleaners.french_cleaners,
    "bbj": cleaners.ghomala_cleaners,
    "en": cleaners.english_cleaners2 # Using english_cleaners2 from create_gnn_data.py
    # Add other languages and their specific cleaners as needed
}

def text_to_sequence_multilingual(text, cleaner_names, lang_id=None):
    '''Converts a string of text to a sequence of IDs corresponding to the symbols in the text.
       Args:
         text: string to convert to a sequence
         cleaner_names: names of the cleaner functions to run the text through (can be a dummy list if lang_id is used for dispatch)
         lang_id: Language ID for language-specific cleaning and phonemization. Expects "fr", "bbj", "en" etc.
       Returns:
         List of integers corresponding to the symbols in the text
    '''
    sequence = []
    clean_text = _clean_text_multilingual(text, cleaner_names, lang_id) # Pass cleaner_names and lang_id
    for symbol in clean_text:
        # Remplace tout caractère inconnu par le symbole de padding '_'
        symbol_id = _symbol_to_id.get(symbol, _symbol_to_id['_'])
        sequence += [symbol_id]
    return sequence

def cleaned_text_to_sequence_multilingual(cleaned_text, lang_id=None):
    '''Converts a string of already cleaned text to a sequence of IDs corresponding to the symbols in the text.
       Args:
         cleaned_text: string to convert to a sequence (already cleaned, e.g., from .cleaned file)
         lang_id: Optional, language ID (for consistent signature, but not directly used here for cleaning)
       Returns:
         List of integers corresponding to the symbols in the text
    '''
    sequence = [_symbol_to_id.get(symbol, _symbol_to_id['_']) for symbol in cleaned_text]
    return sequence

def sequence_to_text_multilingual(sequence):
    '''Converts a sequence of IDs back to a string'''
    result = ''
    for symbol_id in sequence:
        s = _id_to_symbol[symbol_id]
        result += s
    return result

def _clean_text_multilingual(text, cleaner_names, lang_id=None):
    """
    Dispatches to language-specific cleaner based on lang_id, then applies generic cleaners if provided.
    """
    if lang_id and lang_id in _lang_to_specific_cleaner_map:
        text = _lang_to_specific_cleaner_map[lang_id](text)
    else:
        # Fallback to generic cleaners if no specific cleaner found for lang_id
        # or if lang_id is None. Iterate through cleaner_names from hparams.
        for name in cleaner_names:
            if name: # Skip empty cleaner names
                cleaner = getattr(cleaners, name) # Get cleaner from text.cleaners module
                text = cleaner(text)
    return text

if __name__ == "__main__":
    # Example usage for testing
    print("Testing text_multilingual_dispatch.py:")
    
    # Test French
    text_fr = "Bonjour le monde, c'est un test 123."
    # With dispatch, cleaner_names can be generic or empty
    seq_fr = text_to_sequence_multilingual(text_fr, ["basic_cleaners"], "fr")
    print(f"FR Text: '{text_fr}' (lang_id=fr) -> Sequence: {seq_fr}")
    
    # Test English
    text_en = "Hello world, this is a test 123."
    seq_en = text_to_sequence_multilingual(text_en, ["basic_cleaners"], "en")
    print(f"EN Text: '{text_en}' (lang_id=en) -> Sequence: {seq_en}")
    
    # Test Ghomala
    text_gh = "Mǔ yəŋgaə́ wə́ zhyə̂ shwə é. 123"
    seq_gh = text_to_sequence_multilingual(text_gh, ["basic_cleaners"], "bbj") # Use "bbj" as lang_id
    print(f"GH Text: '{text_gh}' (lang_id=bbj) -> Sequence: {seq_gh}")

    # Test without lang_id, using only generic cleaners from cleaner_names
    text_generic = "This is a generic text. 123."
    seq_generic = text_to_sequence_multilingual(text_generic, ["basic_cleaners"])
    print(f"Generic Text: '{text_generic}' (no lang_id) -> Sequence: {seq_generic}")

