import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

# Special tokens
PAD_TOKEN = '<pad>'
SOS_TOKEN = '<sos>'
EOS_TOKEN = '<eos>'
UNK_TOKEN = '<unk>'

SPECIAL_TOKENS = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3

class CharVocab:
    """
    Character vocabulary that maps characters to integers and vice versa.
    """
    def __init__(self, chars=None):
        self.char2idx = {}
        self.idx2char = {}
        
        # Add special tokens first
        for idx, token in enumerate(SPECIAL_TOKENS):
            self.char2idx[token] = idx
            self.idx2char[idx] = token
            
        if chars:
            for char in sorted(set(chars)):
                if char not in self.char2idx:
                    idx = len(self.char2idx)
                    self.char2idx[char] = idx
                    self.idx2char[idx] = char

    def __len__(self):
        return len(self.char2idx)

    def encode(self, text, add_sos=False, add_eos=False):
        indices = [self.char2idx.get(ch, UNK_IDX) for ch in text]
        if add_sos:
            indices = [SOS_IDX] + indices
        if add_eos:
            indices = indices + [EOS_IDX]
        return indices

    def decode(self, indices, remove_special=True):
        chars = []
        for idx in indices:
            if isinstance(idx, torch.Tensor):
                idx = idx.item()
            token = self.idx2char.get(idx, UNK_TOKEN)
            if remove_special:
                if token in [SOS_TOKEN, PAD_TOKEN]:
                    continue
                if token == EOS_TOKEN:
                    break
            chars.append(token)
        return "".join(chars)

    def to_dict(self):
        return {
            'char2idx': self.char2idx,
            'idx2char': {int(k): v for k, v in self.idx2char.items()}
        }

    @classmethod
    def from_dict(cls, data):
        vocab = cls()
        vocab.char2idx = data['char2idx']
        vocab.idx2char = {int(k): v for k, v in data['idx2char'].items()}
        return vocab


def read_tsv(file_path):
    """
    Reads Dakshina TSV file.
    Columns: target_native (Devanagari) \t source_latin (English) \t count
    Returns list of tuples: (source_latin, target_native)
    """
    pairs = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                target_native = parts[0].strip()
                source_latin = parts[1].strip()
                if source_latin and target_native:
                    pairs.append((source_latin, target_native))
    return pairs


def build_vocabularies(train_pairs):
    """
    Build source (Latin) and target (Devanagari) vocabularies from training pairs.
    """
    src_chars = set()
    tgt_chars = set()
    for src, tgt in train_pairs:
        src_chars.update(src)
        tgt_chars.update(tgt)
        
    src_vocab = CharVocab(src_chars)
    tgt_vocab = CharVocab(tgt_chars)
    return src_vocab, tgt_vocab


class TransliterationDataset(Dataset):
    """
    PyTorch Dataset for transliteration pairs.
    """
    def __init__(self, pairs, src_vocab, tgt_vocab):
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src_text, tgt_text = self.pairs[idx]
        # Source gets <eos> at the end
        src_encoded = torch.tensor(self.src_vocab.encode(src_text, add_sos=False, add_eos=True), dtype=torch.long)
        # Target gets <sos> at the start and <eos> at the end
        tgt_encoded = torch.tensor(self.tgt_vocab.encode(tgt_text, add_sos=True, add_eos=True), dtype=torch.long)
        return src_encoded, tgt_encoded, src_text, tgt_text


def collate_transliteration(batch):
    """
    Collate function to dynamically pad variable-length source and target sequences.
    """
    src_tensors = [item[0] for item in batch]
    tgt_tensors = [item[1] for item in batch]
    src_texts = [item[2] for item in batch]
    tgt_texts = [item[3] for item in batch]
    
    src_lengths = torch.tensor([len(s) for s in src_tensors], dtype=torch.long)
    tgt_lengths = torch.tensor([len(t) for t in tgt_tensors], dtype=torch.long)

    # Pad with PAD_IDX (0)
    src_padded = pad_sequence(src_tensors, batch_first=True, padding_value=PAD_IDX)
    tgt_padded = pad_sequence(tgt_tensors, batch_first=True, padding_value=PAD_IDX)

    return {
        'src': src_padded,
        'tgt': tgt_padded,
        'src_lengths': src_lengths,
        'tgt_lengths': tgt_lengths,
        'src_texts': src_texts,
        'tgt_texts': tgt_texts
    }


def get_dataloaders(train_path, dev_path, test_path=None, batch_size=64, num_workers=0):
    """
    Creates train, dev, and test DataLoaders along with source and target vocabularies.
    """
    train_pairs = read_tsv(train_path)
    dev_pairs = read_tsv(dev_path)
    
    src_vocab, tgt_vocab = build_vocabularies(train_pairs)

    train_dataset = TransliterationDataset(train_pairs, src_vocab, tgt_vocab)
    dev_dataset = TransliterationDataset(dev_pairs, src_vocab, tgt_vocab)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_transliteration,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_transliteration,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = None
    if test_path and os.path.exists(test_path):
        test_pairs = read_tsv(test_path)
        test_dataset = TransliterationDataset(test_pairs, src_vocab, tgt_vocab)
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_transliteration,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available()
        )

    return train_loader, dev_loader, test_loader, src_vocab, tgt_vocab
