import random

import pytest

from datasets_pipeline.pinyin import (
    _restore_ambiguous_abbreviations,
    augment_pinyin_sequence,
)


@pytest.mark.parametrize(
    "original, abbreviated",
    [
        (["ke", "ai"], ["k", "ai"]),
        (["zhe", "huang"], ["z", "huang"]),
        (["shi", "ha", "ang"], ["s", "h", "ang"]),
        (["za", "ha", "uang"], ["z", "h", "uang"]),
        (["za", "ha", "u", "ang"], ["z", "h", "u", "ang"]),
        (["za", "ha", "u", "a", "ng"], ["z", "h", "u", "a", "ng"]),
        (["za", "ha", "u", "a", "na", "ga"], ["z", "h", "u", "a", "n", "g"]),
    ],
)
def test_restores_mergeable_windows_of_two_through_six(original, abbreviated):
    assert _restore_ambiguous_abbreviations(original, abbreviated) == original


def test_restores_overlapping_windows_without_scan_order_bias():
    # Both h/a -> ha and a/n -> an must be found before either is restored.
    assert _restore_ambiguous_abbreviations(
        ["hao", "a", "ni"], ["h", "a", "n"]
    ) == ["hao", "a", "ni"]


def test_rechecks_conflicts_exposed_by_restoration():
    assert _restore_ambiguous_abbreviations(
        ["si", "ha", "ng"], ["s", "h", "ng"]
    ) == ["si", "ha", "ng"]


def test_preserves_abbreviations_outside_conflicting_window():
    assert _restore_ambiguous_abbreviations(
        ["ni", "ke", "ai", "hao"], ["n", "k", "ai", "h"]
    ) == ["n", "ke", "ai", "h"]


@pytest.mark.parametrize("syllables", [[], ["kai"], ["xi", "an"], ["ni", "hao"]])
def test_without_augmentation_preserves_original_syllables(syllables):
    assert augment_pinyin_sequence(syllables, {}, random.Random(0)) == syllables


def test_guard_runs_after_vowel_dropping_and_does_not_mutate_input():
    original = ["ni", "ke", "ai", "hao"]
    cfg = {"drop_vowels": 1.0, "vowels_droprate": [1.0, 1.0]}
    assert augment_pinyin_sequence(original, cfg, random.Random(0)) == ["n", "ke", "ai", "h"]
    assert original == ["ni", "ke", "ai", "hao"]


def test_guard_runs_after_last_vowel_dropping():
    assert augment_pinyin_sequence(
        ["neng", "ge"], {"drop_last_vowel": 1.0}, random.Random(0)
    ) == ["neng", "g"]
    assert augment_pinyin_sequence(
        ["n", "ge"], {"drop_last_vowel": 1.0}, random.Random(0)
    ) == ["n", "ge"]


def test_training_labels_follow_restored_syllables(tokenizer):
    from datasets_pipeline.dataset import transform_sample

    sample = transform_sample(
        ["ke", "ai"], tokenizer,
        {"drop_vowels": 1.0, "vowels_droprate": [1.0, 1.0]}, random.Random(0),
    )
    assert tokenizer.decode(sample["input_ids"]) == "keai"
    assert sample["labels"] == [0.0, 1.0, 0.0]
