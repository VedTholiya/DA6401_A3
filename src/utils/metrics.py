from collections import Counter
from ..dataset import PAD_IDX, EOS_IDX, SOS_IDX

def compute_word_accuracy(preds, targets, tgt_vocab):
    """
    Computes exact whole-word match accuracy.
    preds: [batch_size, pred_len] tensor or list of token lists
    targets: [batch_size, tgt_len] tensor or list of token lists
    
    Returns:
        accuracy: float percentage [0, 100]
        correct_count: int
        total_count: int
    """
    if hasattr(preds, 'tolist'):
        preds = preds.tolist()
    if hasattr(targets, 'tolist'):
        targets = targets.tolist()

    correct = 0
    total = len(targets)

    for p, t in zip(preds, targets):
        # Filter special tokens
        p_clean = []
        for x in p:
            if x == EOS_IDX:
                break
            if x not in [PAD_IDX, SOS_IDX]:
                p_clean.append(x)
                
        t_clean = []
        for x in t:
            if x == EOS_IDX:
                break
            if x not in [PAD_IDX, SOS_IDX]:
                t_clean.append(x)

        if p_clean == t_clean:
            correct += 1

    acc = (correct / total * 100.0) if total > 0 else 0.0
    return acc, correct, total


def compute_char_accuracy(preds, targets, tgt_vocab):
    """
    Computes character-level accuracy across sequences.
    """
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


def analyze_errors(sources, targets, predictions):
    """
    Analyzes error categories between target Hindi words and predicted Hindi words:
    - Vowel length errors (e.g. ि vs ी, ु vs ू)
    - Nasalization errors (ं vs ँ)
    - Single vs double consonant errors
    - General edit distance statistics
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

        # Check for vowel length confusion
        has_vowel_error = False
        for v1, v2 in hindi_vowels_short_long:
            if (v1 in tgt and v2 in pred) or (v2 in tgt and v1 in pred):
                has_vowel_error = True
                break
        if has_vowel_error:
            error_types['vowel_length_or_matra'] += 1

        # Check for nasalization error
        if ('ं' in tgt and 'ं' not in pred) or ('ं' not in tgt and 'ं' in pred):
            error_types['nasalization_anusvara'] += 1

        # Check for length difference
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
        'mean_edit_distance': sum(edit_distances) / len(edit_distances) if edit_distances else 0.0,
        'error_breakdown': dict(error_types)
    }
