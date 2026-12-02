import os
import csv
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
    Character vocabulary mapping characters (and optional special/language tokens) to indices.
    """
    def __init__(self, chars=None, extra_tokens=None):
        self.char2idx = {}
        self.idx2char = {}

        # Add base special tokens first
        for idx, token in enumerate(SPECIAL_TOKENS):
            self.char2idx[token] = idx
            self.idx2char[idx] = token

        if extra_tokens:
            for token in sorted(set(extra_tokens)):
                if token not in self.char2idx:
                    idx = len(self.char2idx)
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

    def encode(self, text, add_sos=False, add_eos=False, lang_token=None):
        indices = []
        if add_sos:
            indices.append(SOS_IDX)
        if lang_token is not None and lang_token in self.char2idx:
            indices.append(self.char2idx[lang_token])
        indices.extend(self.char2idx.get(ch, UNK_IDX) for ch in text)
        if add_eos:
            indices.append(EOS_IDX)
        return indices

    def decode(self, indices, remove_special=True):
        chars = []
        for idx in indices:
            if isinstance(idx, torch.Tensor):
                idx = idx.item()
            token = self.idx2char.get(idx, UNK_TOKEN)
            if remove_special:
                if token in (SOS_TOKEN, PAD_TOKEN) or (token.startswith('<') and token.endswith('>') and token != UNK_TOKEN):
                    if token == EOS_TOKEN:
                        break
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


def read_aksharantar_csv(file_path, lang_code=None):
    """
    Reads Aksharantar sampled CSV file.
    Columns: source_latin,target_native (no header)
    Returns list of tuples: (source_latin, target_native, lang_token or None)
    """
    lang_token = f"<lang:{lang_code}>" if lang_code else None
    pairs = []
    with open(file_path, 'r', encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2:
                source_latin = row[0].strip()
                target_native = row[1].strip()
                if source_latin and target_native:
                    pairs.append((source_latin, target_native, lang_token))
    return pairs


def load_aksharantar_splits(root_dir, languages, max_train_per_lang=None):
    """
    Loads train/valid/test splits for one or more languages from aksharantar_sampled.
    Adds a language prefix token when len(languages) > 1 for unified multilingual training.
    """
    use_lang_tag = len(languages) > 1
    train_pairs, dev_pairs, test_pairs = [], [], []
    extra_tokens = []

    for lang in languages:
        lang_dir = os.path.join(root_dir, lang)
        tag = lang if use_lang_tag else None
        if use_lang_tag:
            extra_tokens.append(f"<lang:{lang}>")

        tr = read_aksharantar_csv(os.path.join(lang_dir, f"{lang}_train.csv"), lang_code=tag)
        if max_train_per_lang is not None:
            tr = tr[:max_train_per_lang]
        dv = read_aksharantar_csv(os.path.join(lang_dir, f"{lang}_valid.csv"), lang_code=tag)
        ts = read_aksharantar_csv(os.path.join(lang_dir, f"{lang}_test.csv"), lang_code=tag)

        train_pairs.extend(tr)
        dev_pairs.extend(dv)
        test_pairs.extend(ts)

    return train_pairs, dev_pairs, test_pairs, extra_tokens


def build_vocabularies(train_pairs, extra_src_tokens=None):
    """
    Build source (Latin) and target (Native) vocabularies from training pairs.
    Accepts either (src, tgt) or (src, tgt, lang_token) tuples.
    """
    src_chars = set()
    tgt_chars = set()
    for item in train_pairs:
        src, tgt = item[0], item[1]
        src_chars.update(src)
        tgt_chars.update(tgt)

    src_vocab = CharVocab(src_chars, extra_tokens=extra_src_tokens)
    tgt_vocab = CharVocab(tgt_chars)
    return src_vocab, tgt_vocab


class TransliterationDataset(Dataset):
    """
    PyTorch Dataset for transliteration pairs (single-language or multilingual).
    """
    def __init__(self, pairs, src_vocab, tgt_vocab):
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        item = self.pairs[idx]
        src_text, tgt_text = item[0], item[1]
        lang_token = item[2] if len(item) >= 3 else None

        src_encoded = torch.tensor(
            self.src_vocab.encode(src_text, add_sos=False, add_eos=True, lang_token=lang_token),
            dtype=torch.long,
        )
        tgt_encoded = torch.tensor(
            self.tgt_vocab.encode(tgt_text, add_sos=True, add_eos=True),
            dtype=torch.long,
        )
        return src_encoded, tgt_encoded, src_text, tgt_text, (lang_token or "")


def collate_transliteration(batch):
    """
    Collate function to dynamically pad variable-length source and target sequences.
    """
    src_tensors = [item[0] for item in batch]
    tgt_tensors = [item[1] for item in batch]
    src_texts = [item[2] for item in batch]
    tgt_texts = [item[3] for item in batch]
    lang_tokens = [item[4] for item in batch]

    src_lengths = torch.tensor([len(s) for s in src_tensors], dtype=torch.long)
    tgt_lengths = torch.tensor([len(t) for t in tgt_tensors], dtype=torch.long)

    src_padded = pad_sequence(src_tensors, batch_first=True, padding_value=PAD_IDX)
    tgt_padded = pad_sequence(tgt_tensors, batch_first=True, padding_value=PAD_IDX)

    return {
        'src': src_padded,
        'tgt': tgt_padded,
        'src_lengths': src_lengths,
        'tgt_lengths': tgt_lengths,
        'src_texts': src_texts,
        'tgt_texts': tgt_texts,
        'lang_tokens': lang_tokens,
    }


def get_dataloaders(
    train_path=None,
    dev_path=None,
    test_path=None,
    batch_size=64,
    num_workers=0,
    dataset_type="dakshina",
    aksharantar_root="aksharantar_sampled/aksharantar_sampled",
    languages=None,
    max_train_samples=None,
    max_dev_samples=None,
):
    """
    Creates train, dev, and test DataLoaders along with source and target vocabularies.
    Supports both 'dakshina' (TSV) and 'aksharantar' (single or multilingual CSVs).
    """
    extra_src_tokens = None

    if dataset_type.lower() == "aksharantar":
        langs = languages if languages else ["hin"]
        train_pairs, dev_pairs, test_pairs, extra_src_tokens = load_aksharantar_splits(
            aksharantar_root, langs
        )
    else:
        train_pairs = read_tsv(train_path)
        dev_pairs = read_tsv(dev_path)
        test_pairs = read_tsv(test_path) if (test_path and os.path.exists(test_path)) else None

    if max_train_samples is not None:
        train_pairs = train_pairs[:max_train_samples]
    if max_dev_samples is not None:
        dev_pairs = dev_pairs[:max_dev_samples]

    src_vocab, tgt_vocab = build_vocabularies(train_pairs, extra_src_tokens=extra_src_tokens)

    train_dataset = TransliterationDataset(train_pairs, src_vocab, tgt_vocab)
    dev_dataset = TransliterationDataset(dev_pairs, src_vocab, tgt_vocab)

    pin_mem = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_transliteration,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_transliteration,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )

    test_loader = None
    if test_pairs is not None:
        test_dataset = TransliterationDataset(test_pairs, src_vocab, tgt_vocab)
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_transliteration,
            num_workers=num_workers,
            pin_memory=pin_mem,
        )

    return train_loader, dev_loader, test_loader, src_vocab, tgt_vocab
