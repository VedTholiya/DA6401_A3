from collections import Counter
from ..dataset import PAD_IDX, EOS_IDX, SOS_IDX


def compute_word_accuracy(preds, targets, tgt_vocab=None):
    """
    Computes exact whole-word match accuracy from token ID sequences.
    Returns: (accuracy_pct, correct_count, total_count)
    """
    if hasattr(preds, 'tolist'):
        preds = preds.tolist()
    if hasattr(targets, 'tolist'):
        targets = targets.tolist()

    correct = 0
    total = len(targets)

    for p, t in zip(preds, targets):
        p_clean = []
        for x in p:
            if x == EOS_IDX:
                break
            if x not in (PAD_IDX, SOS_IDX):
                p_clean.append(x)

        t_clean = []
        for x in t:
            if x == EOS_IDX:
                break
            if x not in (PAD_IDX, SOS_IDX):
                t_clean.append(x)

        if p_clean == t_clean:
            correct += 1

    acc = (correct / total * 100.0) if total > 0 else 0.0
    return acc, correct, total


def compute_char_accuracy(preds, targets, tgt_vocab=None):
    """Computes positional character-level accuracy across sequences."""
    if hasattr(preds, 'tolist'):
        preds = preds.tolist()
    if hasattr(targets, 'tolist'):
        targets = targets.tolist()

    total_chars = 0
    correct_chars = 0

    for p, t in zip(preds, targets):
        min_len = min(len(p), len(t))
        for i in range(min_len):
            if t[i] == PAD_IDX:
                break
            if p[i] == t[i]:
                correct_chars += 1
            total_chars += 1

    return (correct_chars / total_chars * 100.0) if total_chars > 0 else 0.0


def levenshtein_distance(s1, s2):
    """Computes minimum edit distance between two strings."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def compute_cer(targets, predictions):
    """Computes Character Error Rate (CER %) = sum(edit_dist) / sum(len(target)) * 100."""
    total_edits = 0
    total_chars = 0
    for tgt, pred in zip(targets, predictions):
        total_edits += levenshtein_distance(tgt, pred)
        total_chars += max(1, len(tgt))
    return (total_edits / total_chars * 100.0) if total_chars > 0 else 0.0


def compute_length_bucketed_accuracy(sources, targets, predictions):
    """
    Breaks down exact word accuracy by source word length:
      - short:  len(src) <= 5
      - medium: 6 <= len(src) <= 10
      - long:   len(src) > 10
    Essential for diagnosing fixed-vector bottlenecks vs. attention/Transformer/xLSTM.
    """
    buckets = {
        "short_<=5": [0, 0],
        "medium_6_10": [0, 0],
        "long_>10": [0, 0],
    }
    for src, tgt, pred in zip(sources, targets, predictions):
        L = len(src)
        if L <= 5:
            key = "short_<=5"
        elif L <= 10:
            key = "medium_6_10"
        else:
            key = "long_>10"
        buckets[key][1] += 1
        if tgt == pred:
            buckets[key][0] += 1

    result = {}
    for key, (corr, tot) in buckets.items():
        result[key] = {
            "accuracy_pct": (corr / tot * 100.0) if tot > 0 else 0.0,
            "correct": corr,
            "total": tot,
        }
    return result


def analyze_errors(sources, targets, predictions):
    """
    Analyzes error categories between target native words and predicted native words:
    - Vowel length/matra errors (Devanagari)
    - Nasalization errors (anusvara)
    - Over-/under-generation & substitution
    - Mean edit distance, CER, and length-bucketed accuracy
    """
    hindi_vowels_short_long = [
        ('ि', 'ी'),
        ('ु', 'ू'),
        ('े', 'ै'),
        ('ो', 'ौ'),
        ('ा', '')
    ]

    error_types = Counter()
    total_samples = len(targets)
    exact_correct = 0
    edit_distances = []

    for src, tgt, pred in zip(sources, targets, predictions):
        dist = levenshtein_distance(tgt, pred)
        edit_distances.append(dist)
        if dist == 0:
            exact_correct += 1
            continue

        has_vowel_error = False
        for v1, v2 in hindi_vowels_short_long:
            if (v1 in tgt and v2 in pred) or (v2 in tgt and v1 in pred):
                has_vowel_error = True
                break
        if has_vowel_error:
            error_types['vowel_length_or_matra'] += 1

        if ('ं' in tgt and 'ं' not in pred) or ('ं' not in tgt and 'ं' in pred):
            error_types['nasalization_anusvara'] += 1

        if len(pred) > len(tgt):
            error_types['over_generation'] += 1
        elif len(pred) < len(tgt):
            error_types['under_generation_truncation'] += 1
        else:
            error_types['same_length_substitution'] += 1

    return {
        'total_samples': total_samples,
        'exact_correct': exact_correct,
        'word_accuracy_pct': (exact_correct / total_samples * 100.0) if total_samples > 0 else 0.0,
        'cer_pct': compute_cer(targets, predictions),
        'mean_edit_distance': sum(edit_distances) / len(edit_distances) if edit_distances else 0.0,
        'length_buckets': compute_length_bucketed_accuracy(sources, targets, predictions),
        'error_breakdown': dict(error_types),
    }
