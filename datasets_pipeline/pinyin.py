import random
from pathlib import Path


_COMPOUND_INITIALS = {"zh", "ch", "sh"}
_SINGLE_INITIALS = set("bpmfdtnlgkhjqxrywzcs")
_PINYIN_SYLLABLES = frozenset(
    (Path(__file__).resolve().parents[1] / "vocabs" / "pinyin_vocab.txt")
    .read_text(encoding="utf-8").split()
)
_MAX_SYLLABLE_CHARS = 6


def split_initial_final(syllable: str):
    if syllable[:2] in _COMPOUND_INITIALS:
        return syllable[:2], syllable[2:]
    if syllable[:1] in _SINGLE_INITIALS:
        return syllable[:1], syllable[1:]
    return "", syllable


def _restore_ambiguous_abbreviations(original, abbreviated):
    """Restore shortened tokens in every mergeable window of 2–6 syllables.

    Collect overlapping matches before restoring, so traversal order cannot
    hide a conflict. Restoration can expose another mergeable window (e.g.
    s/h/ng -> s/ha/ng -> si/ha/ng), so repeat until no abbreviation conflicts.
    """
    result = list(abbreviated)
    while True:
        shortened = {i for i, token in enumerate(result) if token != original[i]}
        if not shortened:
            return result
        restore = set()
        for begin in range(len(result) - 1):
            merged = result[begin]
            for end in range(begin + 1, min(len(result), begin + 6)):
                merged += result[end]
                if len(merged) > _MAX_SYLLABLE_CHARS:
                    break
                if merged in _PINYIN_SYLLABLES:
                    restore.update(shortened.intersection(range(begin, end + 1)))
        if not restore:
            return result
        for index in restore:
            result[index] = original[index]


def augment_pinyin_sequence(pinyin_list, cfg, rng=None):
    """Apply only the three segmentation-relevant abbreviation controls."""
    rng = rng or random
    original = list(pinyin_list)
    result = list(original)
    if rng.random() < cfg.get("drop_vowels", 0.0):
        low, high = cfg.get("vowels_droprate", [0.0, 1.0])
        for index, syllable in enumerate(result):
            initial, final = split_initial_final(syllable)
            if initial and final and rng.random() < rng.uniform(low, high):
                result[index] = initial[0]
    if result and rng.random() < cfg.get("drop_last_vowel", 0.0):
        initial, final = split_initial_final(result[-1])
        if initial and final:
            result[-1] = initial[0]
    return _restore_ambiguous_abbreviations(original, result)
