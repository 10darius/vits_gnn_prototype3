import time
import os
import random
import numpy as np
import torch
import torch.utils.data

import commons 
from mel_processing import spectrogram_torch
from utils import load_wav_to_torch, load_filepaths_and_text
# from text import text_to_sequence, cleaned_text_to_sequence # Original imports
from text.text_multilingual_dispatch import text_to_sequence_multilingual, cleaned_text_to_sequence_multilingual # New imports for multilingual
from pathlib import Path


class TextAudioLoader(torch.utils.data.Dataset):
    """
        1) loads audio, text pairs
        2) normalizes text and converts them to sequences of integers
        3) computes spectrograms from audio files.
    """
    def __init__(self, audiopaths_and_text, hparams):
        self.audiopaths_and_text = load_filepaths_and_text(audiopaths_and_text)
        self.text_cleaners  = hparams.text_cleaners
        self.max_wav_value  = hparams.max_wav_value
        self.sampling_rate  = hparams.sampling_rate
        self.filter_length  = hparams.filter_length 
        self.hop_length     = hparams.hop_length 
        self.win_length     = hparams.win_length
        self.sampling_rate  = hparams.sampling_rate 

        self.cleaned_text = getattr(hparams, "cleaned_text", False)

        self.add_blank = hparams.add_blank
        self.min_text_len = getattr(hparams, "min_text_len", 1)
        self.max_text_len = getattr(hparams, "max_text_len", 190)

        random.seed(1234)
        random.shuffle(self.audiopaths_and_text)
        self._filter()


    def _filter(self):
        """
        Filter text & store spec lengths
        """
        # Store spectrogram lengths for Bucketing
        # wav_length ~= file_size / (wav_channels * Bytes per dim) = file_size / (1 * 2)
        # spec_length = wav_length // hop_length

        audiopaths_and_text_new = []
        lengths = []
        for audiopath, text in self.audiopaths_and_text:
            if self.min_text_len <= len(text) and len(text) <= self.max_text_len:
                audiopaths_and_text_new.append([audiopath, text])
                lengths.append(os.path.getsize(audiopath) // (2 * self.hop_length))
        self.audiopaths_and_text = audiopaths_and_text_new
        self.lengths = lengths

    def get_audio_text_pair(self, audiopath_and_text):
        # separate filename and text
        audiopath, text = audiopath_and_text[0], audiopath_and_text[1]
        text = self.get_text(text)
        spec, wav = self.get_audio(audiopath)
        return (text, spec, wav)

    def get_audio(self, filename):
        audio, sampling_rate = load_wav_to_torch(filename)
        if sampling_rate != self.sampling_rate:
            raise ValueError("{} {} SR doesn't match target {} SR".format(
                sampling_rate, self.sampling_rate))
        audio_norm = audio / self.max_wav_value
        audio_norm = audio_norm.unsqueeze(0)
        spec_filename = filename.replace(".wav", ".spec.pt")
        if os.path.exists(spec_filename):
            spec = torch.load(spec_filename)
        else:
            spec = spectrogram_torch(audio_norm, self.filter_length,
                self.sampling_rate, self.hop_length, self.win_length,
                center=False)
            spec = torch.squeeze(spec, 0)
            torch.save(spec, spec_filename)
        return spec, audio_norm

    def get_text(self, text):
        # This loader is mono-lingual, so lang_id is not dynamic here.
        # But we use the multilingual text processing functions for consistency
        if self.cleaned_text:
            text_norm = cleaned_text_to_sequence_multilingual(text) 
        else:
            text_norm = text_to_sequence_multilingual(text, self.text_cleaners) 
        if self.add_blank:
            text_norm = commons.intersperse(text_norm, 0)
        text_norm = torch.LongTensor(text_norm)
        return text_norm

    def __getitem__(self, index):
        return self.get_audio_text_pair(self.audiopaths_and_text[index])

    def __len__(self):
        return len(self.audiopaths_and_text)


class TextAudioCollate():
    """ Zero-pads model inputs and targets
    """
    def __init__(self, return_ids=False):
        self.return_ids = return_ids

    def __call__(self, batch):
        """Collate's training batch from normalized text and aduio
        PARAMS
        ------
        batch: [text_normalized, spec_normalized, wav_normalized]
        """
        # Right zero-pad all one-hot text sequences to max input length
        _, ids_sorted_decreasing = torch.sort(
            torch.LongTensor([x[1].size(1) for x in batch]),
            dim=0, descending=True)

        max_text_len = max([len(x[0]) for x in batch])
        max_spec_len = max([x[1].size(1) for x in batch])
        max_wav_len = max([x[2].size(1) for x in batch])

        text_lengths = torch.LongTensor(len(batch))
        spec_lengths = torch.LongTensor(len(batch))
        wav_lengths = torch.LongTensor(len(batch))

        text_padded = torch.LongTensor(len(batch), max_text_len)
        spec_padded = torch.FloatTensor(len(batch), batch[0][1].size(0), max_spec_len)
        wav_padded = torch.FloatTensor(len(batch), 1, max_wav_len)
        text_padded.zero_()
        spec_padded.zero_()
        wav_padded.zero_()
        for i in range(len(ids_sorted_decreasing)):
            row = batch[ids_sorted_decreasing[i]]

            text = row[0]
            text_padded[i, :text.size(0)] = text
            text_lengths[i] = text.size(0)

            spec = row[1]
            spec_padded[i, :, :spec.size(1)] = spec
            spec_lengths[i] = spec.size(1)

            wav = row[2]
            wav_padded[i, :, :wav.size(1)] = wav
            wav_lengths[i] = wav.size(1)

        if self.return_ids:
            return text_padded, text_lengths, spec_padded, spec_lengths, wav_padded, wav_lengths, ids_sorted_decreasing
        return text_padded, text_lengths, spec_padded, spec_lengths, wav_padded, wav_lengths


"""Multi speaker version"""
class TextAudioSpeakerLoader(torch.utils.data.Dataset):
    """
        1) loads audio, text, speaker_id, lang_id pairs
        2) normalizes text and converts them to sequences of integers
        3) computes spectrograms from audio files.
    """
    def __init__(self, audiopaths_text_sid_lang, hparams): # Renamed variable for clarity, expects 4 elements
        # load_filepaths_and_text will return a list of lists, each inner list has 4 elements
        self.audiopaths_text_sid_lang = load_filepaths_and_text(audiopaths_text_sid_lang) 
        self.text_cleaners = hparams.text_cleaners
        self.max_wav_value = hparams.max_wav_value
        self.sampling_rate = hparams.sampling_rate
        self.filter_length  = hparams.filter_length
        self.hop_length     = hparams.hop_length
        self.win_length     = hparams.win_length
        self.sampling_rate  = hparams.sampling_rate

        self.cleaned_text = getattr(hparams, "cleaned_text", False)

        self.add_blank = hparams.add_blank
        self.min_text_len = getattr(hparams, "min_text_len", 1)
        self.max_text_len = getattr(hparams, "max_text_len", 190)

        random.seed(1234)
        random.shuffle(self.audiopaths_text_sid_lang) 
        self._filter()

    def _filter(self):
        """
        Filter text & store spec lengths
        Now handles 4-element entries: audiopath, text, sid, lang_id
        """
        audiopaths_text_sid_lang_new = [] 
        lengths = []
        for audiopath, text, sid, lang_id in self.audiopaths_text_sid_lang: # Unpack 4 values
            if self.min_text_len <= len(text) and len(text) <= self.max_text_len:
                audiopaths_text_sid_lang_new.append([audiopath, text, sid, lang_id]) # Store all 4 values
                lengths.append(os.path.getsize(audiopath) // (2 * self.hop_length))
        self.audiopaths_text_sid_lang = audiopaths_text_sid_lang_new 
        self.lengths = lengths

    def get_audio_text_speaker_pair(self, audiopath_text_sid_lang_entry): # Renamed for clarity
        # separate filename, text, speaker_id and lang_id
        audiopath, text, sid, lang_id = audiopath_text_sid_lang_entry[0], audiopath_text_sid_lang_entry[1], audiopath_text_sid_lang_entry[2], audiopath_text_sid_lang_entry[3] # Unpack 4 values
        text = self.get_text(text, lang_id) # Pass lang_id to get_text
        spec, wav = self.get_audio(audiopath)
        sid = self.get_sid(sid)
        return (text, spec, wav, sid, lang_id) # Return lang_id as well

    def get_audio(self, filename):
        audio, sampling_rate = load_wav_to_torch(filename)
        if sampling_rate != self.sampling_rate:
            raise ValueError("{} {} SR doesn't match target {} SR".format(
                sampling_rate, self.sampling_rate))
        audio_norm = audio / self.max_wav_value
        audio_norm = audio_norm.unsqueeze(0)
        spec_filename = filename.replace(".wav", ".spec.pt")
        if os.path.exists(spec_filename):
            spec = torch.load(spec_filename)
        else:
            spec = spectrogram_torch(audio_norm, self.filter_length,
                self.sampling_rate, self.hop_length, self.win_length,
                center=False)
            spec = torch.squeeze(spec, 0)
            torch.save(spec, spec_filename)
        return spec, audio_norm

    def get_text(self, text, lang_id): # Added lang_id
        if self.cleaned_text:
            text_norm = cleaned_text_to_sequence_multilingual(text, lang_id) # Pass lang_id
        else:
            text_norm = text_to_sequence_multilingual(text, self.text_cleaners, lang_id) # Pass lang_id
        if self.add_blank:
            text_norm = commons.intersperse(text_norm, 0)
        text_norm = torch.LongTensor(text_norm)
        return text_norm

    def get_sid(self, sid):
        sid = torch.LongTensor([int(sid)])
        return sid

    def __getitem__(self, index):
        return self.get_audio_text_speaker_pair(self.audiopaths_text_sid_lang[index]) # Changed variable name

    def __len__(self):
        return len(self.audiopaths_text_sid_lang) # Changed variable name


class TextAudioSpeakerCollate():
    """ Zero-pads model inputs and targets
    """
    def __init__(self, return_ids=False):
        self.return_ids = return_ids

    def __call__(self, batch):
        """Collate's training batch from normalized text, audio, speaker identities, and language IDs
        PARAMS
        ------
        batch: [text_normalized, spec_normalized, wav_normalized, sid, lang_id]
        """
        # Right zero-pad all one-hot text sequences to max input length
        _, ids_sorted_decreasing = torch.sort(
            torch.LongTensor([x[1].size(1) for x in batch]),
            dim=0, descending=True)

        max_text_len = max([len(x[0]) for x in batch])
        max_spec_len = max([x[1].size(1) for x in batch])
        max_wav_len = max([x[2].size(1) for x in batch])

        text_lengths = torch.LongTensor(len(batch))
        spec_lengths = torch.LongTensor(len(batch))
        wav_lengths = torch.LongTensor(len(batch))
        sid = torch.LongTensor(len(batch))
        lang_ids = [] # Added for lang_id

        text_padded = torch.LongTensor(len(batch), max_text_len)
        spec_padded = torch.FloatTensor(len(batch), batch[0][1].size(0), max_spec_len)
        wav_padded = torch.FloatTensor(len(batch), 1, max_wav_len)
        text_padded.zero_()
        spec_padded.zero_()
        wav_padded.zero_()
        for i in range(len(ids_sorted_decreasing)):
            row = batch[ids_sorted_decreasing[i]]

            text = row[0]
            text_padded[i, :text.size(0)] = text
            text_lengths[i] = text.size(0)

            spec = row[1]
            spec_padded[i, :, :spec.size(1)] = spec
            spec_lengths[i] = spec.size(1)

            wav = row[2]
            wav_padded[i, :, :wav.size(1)] = wav
            wav_lengths[i] = wav.size(1)

            sid[i] = row[3]
            lang_ids.append(row[4]) # Append lang_id

        if self.return_ids:
            return text_padded, text_lengths, spec_padded, spec_lengths, wav_padded, wav_lengths, sid, lang_ids, ids_sorted_decreasing
        return text_padded, text_lengths, spec_padded, spec_lengths, wav_padded, wav_lengths, sid, lang_ids


class DistributedBucketSampler(torch.utils.data.distributed.DistributedSampler):
    """
    Maintain similar input lengths in a batch.
    Length groups are specified by boundaries.
    Ex) boundaries = [b1, b2, b3] -> any batch is included either {x | b1 < length(x) <=b2} or {x | b2 < length(x) <= b3}.
  
    It removes samples which are not included in the boundaries.
    Ex) boundaries = [b1, b2, b3] -> any x s.t. length(x) <= b1 or length(x) > b3 are discarded.
    """
    def __init__(self, dataset, batch_size, boundaries, num_replicas=None, rank=None, shuffle=True):
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle)
        self.lengths = dataset.lengths
        self.batch_size = batch_size
        self.boundaries = boundaries
  
        self.buckets, self.num_samples_per_bucket = self._create_buckets()
        self.total_size = sum(self.num_samples_per_bucket)
        self.num_samples = self.total_size // self.num_replicas
  
    def _create_buckets(self):
        buckets = [[] for _ in range(len(self.boundaries) - 1)]
        for i in range(len(self.lengths)):
            length = self.lengths[i]
            idx_bucket = self._bisect(length)
            if idx_bucket != -1:
                buckets[idx_bucket].append(i)
  
        for i in range(len(buckets) - 1, 0, -1):
            if len(buckets[i]) == 0:
                buckets.pop(i)
                self.boundaries.pop(i+1)
  
        num_samples_per_bucket = []
        for i in range(len(buckets)):
            len_bucket = len(buckets[i])
            total_batch_size = self.num_replicas * self.batch_size
            rem = (total_batch_size - (len_bucket % total_batch_size)) % total_batch_size
            num_samples_per_bucket.append(len_bucket + rem)
        return buckets, num_samples_per_bucket
  
    def __iter__(self):
      # deterministically shuffle based on epoch
      g = torch.Generator()
      g.manual_seed(self.epoch)
  
      indices = []
      if self.shuffle:
          for bucket in self.buckets:
              indices.append(torch.randperm(len(bucket), generator=g).tolist())
      else:
          for bucket in self.buckets:
              indices.append(list(range(len(bucket))))
  
      batches = []
      for i in range(len(self.buckets)):
          bucket = self.buckets[i]
          len_bucket = len(bucket)
          ids_bucket = indices[i]
          num_samples_bucket = self.num_samples_per_bucket[i]
  
          # add extra samples to make it evenly divisible
          rem = num_samples_bucket - len_bucket
          ids_bucket = ids_bucket + ids_bucket * (rem // len_bucket) + ids_bucket[:(rem % len_bucket)]
  
          # subsample
          ids_bucket = ids_bucket[self.rank::self.num_replicas]
  
          # batching
          for j in range(len(ids_bucket) // self.batch_size):
              batch = [bucket[idx] for idx in ids_bucket[j*self.batch_size:(j+1)*self.batch_size]]
              batches.append(batch)
  
      if self.shuffle:
          batch_ids = torch.randperm(len(batches), generator=g).tolist()
          batches = [batches[i] for i in batch_ids]
      self.batches = batches
  
      assert len(self.batches) * self.batch_size == self.num_samples
      return iter(self.batches)
  
    def _bisect(self, x, lo=0, hi=None):
      if hi is None:
          hi = len(self.boundaries) - 1
  
      if hi > lo:
          mid = (hi + lo) // 2
          if self.boundaries[mid] < x and x <= self.boundaries[mid+1]:
              return mid
          elif x <= self.boundaries[mid]:
              return self._bisect(x, lo, mid)
          else:
              return self._bisect(x, mid + 1, hi)
      else:
          return -1

    def __len__(self):
        return self.num_samples // self.batch_size


class TextAudioGraphLoader(TextAudioLoader):
    """
    Extends TextAudioLoader for single-speaker datasets to also load GNN-related data.
    If gnn_data_dir is None, returns None for graph_data and alignment_map.
    """
    def __init__(self, audiopaths_and_text, hparams):
        super().__init__(audiopaths_and_text, hparams)
        gnn_dir = getattr(hparams, "gnn_data_dir", None)
        self.gnn_data_dir = Path(gnn_dir) if gnn_dir is not None else None

    def __getitem__(self, index):
        # Get the standard data from the parent class
        text, spec, wav = self.get_audio_text_pair(self.audiopaths_and_text[index])
        
        # If no GNN data directory configured, return None
        if self.gnn_data_dir is None:
            return (text, spec, wav, None, None)
        
        # Construct the path to the GNN data file
        audiopath = self.audiopaths_and_text[index][0]
        audio_filename = Path(audiopath).stem
        gnn_data_path = self.gnn_data_dir / f"{audio_filename}.pt"
        
        # Load the GNN data
        try:
            # Try with weights_only=False for PyTorch >= 2.6
            try:
                gnn_data = torch.load(gnn_data_path, weights_only=False)
            except TypeError:
                # Fallback for older PyTorch versions that don't support weights_only
                gnn_data = torch.load(gnn_data_path)
            graph_data = gnn_data['graph_data']
            alignment_map = gnn_data['alignment_map']
        except FileNotFoundError:
            print(f"Warning: GNN data not found for {audiopath}. Returning None.")
            graph_data = None
            alignment_map = None

        return (text, spec, wav, graph_data, alignment_map)

class TextAudioGraphCollate():
    """
    Zero-pads model inputs and targets, and handles batching of graph data for single-speaker datasets.
    """
    def __init__(self, return_ids=False):
        self.return_ids = return_ids

    def __call__(self, batch):
        """Collate's training batch from normalized text, audio, and graph data
        PARAMS
        ------
        batch: [text_normalized, spec_normalized, wav_normalized, graph_data, alignment_map]
        """
        from torch_geometric.data import Batch
        
        # Filter out items where graph_data or alignment_map is None
        original_len = len(batch)
        batch = [b for b in batch if b[3] is not None and b[4] is not None]
        if len(batch) == 0:
          return (None,) * 8

        if len(batch) < original_len:
            pass

        _, ids_sorted_decreasing = torch.sort(
            torch.LongTensor([x[1].size(1) for x in batch]),
            dim=0, descending=True)

        max_text_len = max([len(x[0]) for x in batch])
        max_spec_len = max([x[1].size(1) for x in batch])
        max_wav_len = max([x[2].size(1) for x in batch])
        max_align_len = max([len(x[4]) for x in batch])

        text_lengths = torch.LongTensor(len(batch))
        spec_lengths = torch.LongTensor(len(batch))
        wav_lengths = torch.LongTensor(len(batch))
        
        text_padded = torch.LongTensor(len(batch), max_text_len)
        spec_padded = torch.FloatTensor(len(batch), batch[0][1].size(0), max_spec_len)
        wav_padded = torch.FloatTensor(len(batch), 1, max_wav_len)
        align_padded = torch.LongTensor(len(batch), max_align_len)

        text_padded.zero_()
        spec_padded.zero_()
        wav_padded.zero_()
        align_padded.zero_()

        graph_list = [row[3] for row in batch]
        graph_batch = Batch.from_data_list(graph_list)

        for i in range(len(ids_sorted_decreasing)):
            row_idx = ids_sorted_decreasing[i]
            row = batch[row_idx]

            text = row[0]
            text_padded[i, :text.size(0)] = text
            text_lengths[i] = text.size(0)

            spec = row[1]
            spec_padded[i, :, :spec.size(1)] = spec
            spec_lengths[i] = spec.size(1)

            wav = row[2]
            wav_padded[i, :, :wav.size(1)] = wav
            wav_lengths[i] = wav.size(1)

            alignment_map = row[4]
            if isinstance(alignment_map, torch.Tensor):
                align_padded[i, :alignment_map.size(0)] = alignment_map
            else: # Assuming it's a list
                align_padded[i, :len(alignment_map)] = torch.LongTensor(alignment_map)

        if self.return_ids:
            return text_padded, text_lengths, spec_padded, spec_lengths, wav_padded, wav_lengths, graph_batch, align_padded, ids_sorted_decreasing
        
        return text_padded, text_lengths, spec_padded, spec_lengths, wav_padded, wav_lengths, graph_batch, align_padded

class TextAudioSpeakerGraphLoader(TextAudioSpeakerLoader):
    """
    Extends TextAudioSpeakerLoader to also load GNN-related data.
    If gnn_data_dir is None, returns None for graph_data and alignment_map.
    """
    def __init__(self, audiopaths_text_sid_lang, hparams):
        super().__init__(audiopaths_text_sid_lang, hparams)
        gnn_dir = getattr(hparams, "gnn_data_dir", None)
        self.gnn_data_dir = Path(gnn_dir) if gnn_dir is not None else None

    def __getitem__(self, index):
        # Get the standard data from the parent class
        text, spec, wav, sid, lang_id = self.get_audio_text_speaker_pair(self.audiopaths_text_sid_lang[index])
        
        # If no GNN data directory configured, return None for graph data
        if self.gnn_data_dir is None:
            return (text, spec, wav, sid, None, None)
        
        # Construct the path to the GNN data file
        audiopath = self.audiopaths_text_sid_lang[index][0]
        audio_filename = Path(audiopath).stem
        gnn_data_path = self.gnn_data_dir / f"{audio_filename}.pt"
        
        # Load the GNN data
        try:
            # Recommended way for PyTorch >= 1.6
            gnn_data = torch.load(gnn_data_path, map_location='cpu')
            graph_data = gnn_data['graph_data']
            alignment_map = gnn_data['alignment_map']
        except FileNotFoundError:
            # print(f"Warning: GNN data not found for {audiopath}. Returning None.")
            graph_data = None
            alignment_map = None
        except Exception as e:
            # print(f"Error loading GNN data for {audiopath}: {e}")
            graph_data = None
            alignment_map = None

        return (text, spec, wav, sid, graph_data, alignment_map)


class TextAudioSpeakerGraphCollate():
    """
    Zero-pads model inputs and targets, and handles batching of graph data for multi-speaker datasets.
    """
    def __init__(self, return_ids=False):
        self.return_ids = return_ids

    def __call__(self, batch):
        """Collate's training batch from normalized text, audio, speaker ID, and graph data
        PARAMS
        ------
        batch: [text_normalized, spec_normalized, wav_normalized, sid, graph_data, alignment_map]
        """
        # Filter out items where graph_data or alignment_map is None
        # This can happen if GNN data is missing for some files
        original_len = len(batch)
        batch = [b for b in batch if b[4] is not None and b[5] is not None]
        if len(batch) == 0:
          # print("Warning: All items in batch were filtered out because of missing GNN data. Returning None.")
          return (None,) * 9 # Return a tuple of Nones matching the expected output structure

        if len(batch) < original_len:
            # print(f"Warning: Filtered out {original_len - len(batch)} items from batch due to missing GNN data.")
            pass


        from torch_geometric.data import Batch
        
        # Right zero-pad all one-hot text sequences to max input length
        _, ids_sorted_decreasing = torch.sort(
            torch.LongTensor([x[1].size(1) for x in batch]),
            dim=0, descending=True)

        max_text_len = max([len(x[0]) for x in batch])
        max_spec_len = max([x[1].size(1) for x in batch])
        max_wav_len = max([x[2].size(1) for x in batch])
        # Find max length for alignment map, accounting for potential tensors or lists
        max_align_len = 0
        for x in batch:
            align_map = x[5]
            if isinstance(align_map, torch.Tensor):
                max_align_len = max(max_align_len, align_map.size(0))
            elif isinstance(align_map, list):
                max_align_len = max(max_align_len, len(align_map))


        text_lengths = torch.LongTensor(len(batch))
        spec_lengths = torch.LongTensor(len(batch))
        wav_lengths = torch.LongTensor(len(batch))
        sid = torch.LongTensor(len(batch))
        
        text_padded = torch.LongTensor(len(batch), max_text_len)
        spec_padded = torch.FloatTensor(len(batch), batch[0][1].size(0), max_spec_len)
        wav_padded = torch.FloatTensor(len(batch), 1, max_wav_len)
        align_padded = torch.LongTensor(len(batch), max_align_len) # Padded alignment map

        text_padded.zero_()
        spec_padded.zero_()
        wav_padded.zero_()
        align_padded.zero_()

        # Batch graph data
        graph_list = [row[4] for row in batch]
        graph_batch = Batch.from_data_list(graph_list)

        for i in range(len(ids_sorted_decreasing)):
            row_idx = ids_sorted_decreasing[i]
            row = batch[row_idx]

            text = row[0]
            text_padded[i, :text.size(0)] = text
            text_lengths[i] = text.size(0)

            spec = row[1]
            spec_padded[i, :, :spec.size(1)] = spec
            spec_lengths[i] = spec.size(1)

            wav = row[2]
            wav_padded[i, :, :wav.size(1)] = wav
            wav_lengths[i] = wav.size(1)

            sid[i] = row[3]
            
            alignment_map = row[5]
            if isinstance(alignment_map, torch.Tensor):
                align_padded[i, :alignment_map.size(0)] = alignment_map
            else: # Assuming it's a list
                align_padded[i, :len(alignment_map)] = torch.LongTensor(alignment_map)


        if self.return_ids:
            return text_padded, text_lengths, spec_padded, spec_lengths, wav_padded, wav_lengths, sid, graph_batch, align_padded, ids_sorted_decreasing
        
        # Return sid, graph_batch, and align_padded for the trainer
        return text_padded, text_lengths, spec_padded, spec_lengths, wav_padded, wav_lengths, sid, graph_batch, align_padded

