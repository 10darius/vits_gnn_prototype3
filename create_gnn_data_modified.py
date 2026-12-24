import argparse
import os
import json
import torch
import spacy
from tqdm import tqdm
from pathlib import Path

# import commons # We will implement custom intersperse
from text.cleaners import french_cleaners, ghomala_cleaners, english_cleaners2
from text.symbols import symbols
from torch_geometric.data import Data

try:
    nlp_fr = spacy.load("fr_core_news_sm")
except OSError:
    print("Downloading fr_core_news_sm model...")
    spacy.cli.download("fr_core_news_sm")
    nlp_fr = spacy.load("fr_core_news_sm")

try:
    nlp_en = spacy.load("en_core_web_sm")
except OSError:
    print("Downloading en_core_web_sm model...")
    spacy.cli.download("en_core_web_sm")
    nlp_en = spacy.load("en_core_web_sm")

# For Ghomala, we can reuse the French model for tokenization as a proxy
nlp_gh = nlp_fr

def intersperse_with_alignment(phoneme_ids_list, alignment_map_list, blank_id):
    """
    Intersperse blank_id in phoneme_ids_list and corresponding word index in alignment_map_list.
    Ensures phoneme_ids and alignment_map have identical lengths after interspersion.
    """
    if not phoneme_ids_list:
        return [], []

    interspersed_phonemes = [blank_id]
    interspersed_alignment = [alignment_map_list[0] if alignment_map_list else 0] # Assign to first word's idx or 0
    
    for i, ph_id in enumerate(phoneme_ids_list):
        interspersed_phonemes.append(ph_id)
        interspersed_alignment.append(alignment_map_list[i])
        interspersed_phonemes.append(blank_id)
        interspersed_alignment.append(alignment_map_list[i]) # Assign blank to current phoneme's word
    
    return interspersed_phonemes, interspersed_alignment


def get_phonemes_tokens_and_alignment(text, lang_cleaner, nlp_model):
    doc = nlp_model(text)
    initial_tokens = [token for token in doc]

    final_tokens_text = []
    all_phonemes = []
    alignment_map = []
    
    current_word_idx = 0
    for token in initial_tokens:
        if not token.is_punct and not token.is_space:
            phonemes_str = lang_cleaner(token.text)
            phonemes_for_word = phonemes_str.split()
            
            if phonemes_for_word:
                final_tokens_text.append(token.text)
                all_phonemes.extend(phonemes_for_word)
                alignment_map.extend([current_word_idx] * len(phonemes_for_word))
                current_word_idx += 1

    return final_tokens_text, all_phonemes, alignment_map # Return list for intersperse_with_alignment

def build_graph(tokens: list, lang, graph_type='dependency'): # Renamed and added graph_type
    if graph_type == 'sequential': # Force sequential graph
        return build_sequential_graph(tokens)

    # Original dependency graph logic
    if lang == 'fr':
        nlp = nlp_fr
    elif lang == 'en':
        nlp = nlp_en
    else:
        # Fallback for languages without a specific dependency parser model (like Ghomala)
        # This branch is now only reached if graph_type is 'dependency' and lang is not fr/en
        return build_sequential_graph(tokens)

    doc_for_dep = nlp(" ".join(tokens))
    
    valid_dep_tokens = [token for token in doc_for_dep if not token.is_punct and not token.is_space]
    
    if not valid_dep_tokens:
        return None

    x = []
    edge_index = []

    node_idx_map = {orig_token.i: i for i, orig_token in enumerate(doc_for_dep) if not orig_token.is_punct and not orig_token.is_space}

    for i, token in enumerate(valid_dep_tokens):
        x.append(torch.tensor([i])) 

        if token.head.i in node_idx_map:
            head_idx_in_valid_tokens = node_idx_map[token.head.i]
            current_idx_in_valid_tokens = i
            
            if head_idx_in_valid_tokens < len(valid_dep_tokens) and current_idx_in_valid_tokens < len(valid_dep_tokens):
                edge_index.append([head_idx_in_valid_tokens, current_idx_in_valid_tokens])
                edge_index.append([current_idx_in_valid_tokens, head_idx_in_valid_tokens])

    if not x:
        return None

    x = torch.stack(x)
    if not edge_index:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor(edge_index).t().contiguous()

    return Data(x=x, edge_index=edge_index)

def build_sequential_graph(tokens: list, k=2):
    if not tokens:
        return None

    x = torch.stack([torch.tensor([i]) for i, _ in enumerate(tokens)])

    edge_index = []
    for i in range(len(tokens)):
        for j in range(1, k + 1):
            if i + j < len(tokens):
                edge_index.append([i, i+j])
                edge_index.append([i+j, i]) # Bidirectional

    if not edge_index:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor(edge_index).t().contiguous()

    return Data(x=x, edge_index=edge_index)

def process_filelist(base_dir, filelist_path_relative, output_dir, graph_type='dependency'): # Added graph_type
    output_dir.mkdir(parents=True, exist_ok=True)
    filelist_path = base_dir / filelist_path_relative
    
    with open(filelist_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    blank_id = symbols.index('_') # Get blank symbol ID once

    for line in tqdm(lines, desc=f"Processing {filelist_path.name}"):
        parts = line.strip().split('|')
        if len(parts) < 4:
            tqdm.write(f"Skipping malformed line: {line.strip()}")
            continue
        
        audio_path, text, speaker_id, lang = parts
        audio_filename = Path(audio_path).stem

        cleaner = None
        nlp_model = None
        if lang == 'fr':
            cleaner = french_cleaners
            nlp_model = nlp_fr
        elif lang == 'bbj':
             cleaner = ghomala_cleaners
             nlp_model = nlp_gh # Using French NLP model for tokenization as a proxy
        elif lang == 'en':
            cleaner = english_cleaners2
            nlp_model = nlp_en
        else:
            tqdm.write(f"Skipping unsupported language '{lang}' for entry: {audio_path}")
            continue

        tokens, phonemes, alignment_map = get_phonemes_tokens_and_alignment(text, cleaner, nlp_model)

        if not tokens or not phonemes or not alignment_map:
            tqdm.write(f"Skipping empty entry for {audio_path}")
            continue

        phoneme_ids = [symbols.index(p) if p in symbols else symbols.index('<unk>') for p in phonemes]
        
        phoneme_ids_with_blanks, alignment_map_with_blanks = intersperse_with_alignment(phoneme_ids, alignment_map, blank_id)
        
        phoneme_ids = torch.LongTensor(phoneme_ids_with_blanks)
        alignment_map = torch.LongTensor(alignment_map_with_blanks)
        
        graph_data = build_graph(tokens, lang, graph_type) # Pass graph_type to the renamed function
        
        if graph_data is None:
            tqdm.write(f"Skipping entry with no graph data for {audio_path}")
            continue

        output_filepath = output_dir / f"{audio_filename}.pt"
        torch.save({
            'phoneme_ids': phoneme_ids,
            'graph_data': graph_data,
            'alignment_map': alignment_map,
        }, output_filepath)

def main():
    parser = argparse.ArgumentParser(description="Generate GNN-specific data from VITS filelists.")
    parser.add_argument("--config", type=str, required=True, help="Path to HParams config file")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save processed GNN data.")
    parser.add_argument("--graph_type", type=str, default="dependency", choices=["dependency", "sequential"],
                        help="Type of graph to build: 'dependency' (spaCy-based) or 'sequential' (neighborhood).") # New argument
    
    args = parser.parse_args()
    # Assuming project_root is the directory where this script is located
    project_root = Path(os.getcwd()) 

    with open(project_root / args.config, 'r', encoding='utf-8') as f:
        hps = json.load(f)

    output_path = project_root / args.output_dir
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Processing training data...")
    # The filelist path in HParams config is relative to the project root or current working directory
    training_filelist_relative = Path(hps["data"]["training_files"])
    process_filelist(project_root, training_filelist_relative, output_path, args.graph_type)

    print(f"Processing validation data...")
    validation_filelist_relative = Path(hps["data"]["validation_files"])
    process_filelist(project_root, validation_filelist_relative, output_path, args.graph_type)

    print(f"GNN data generation complete.")

if __name__ == "__main__":
    main()
