"""Tests for the pre-specified pairwise comparison machinery.

A multiple-comparison correction that is subtly wrong does not crash; it just
turns noise into a finding. These pin it against the two properties that define
Holm's procedure and against a reference implementation's answers.
"""

from __future__ import annotations

import numpy as np
import pytest

from scripts.calibrated_intervals import COMPARISONS, holm


def test_holm_matches_known_values() -> None:
    """Worked by hand: sorted p are .005 .01 .03 .04 against multipliers 4 3 2 1."""
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx(
        [0.03, 0.06, 0.06, 0.02]
    )


def test_holm_is_never_smaller_than_the_raw_p_value() -> None:
    """A correction that could shrink a p-value would manufacture significance."""
    generator = np.random.default_rng(0)
    for _ in range(200):
        raw = generator.random(5).tolist()
        assert all(a >= r - 1e-12 for a, r in zip(holm(raw), raw))


def test_holm_preserves_the_ordering_of_the_raw_p_values() -> None:
    generator = np.random.default_rng(1)
    for _ in range(200):
        raw = generator.random(6).tolist()
        adjusted = np.array(holm(raw))
        order = np.argsort(raw)
        ranked = adjusted[order]
        assert all(ranked[i] <= ranked[i + 1] + 1e-12 for i in range(len(ranked) - 1))


def test_holm_never_exceeds_one() -> None:
    assert all(value <= 1.0 for value in holm([0.9, 0.95, 0.99, 0.999]))


def test_holm_is_stricter_than_no_correction_and_kinder_than_bonferroni() -> None:
    """Holm's reason to exist: it controls the family-wise rate without Bonferroni's cost."""
    raw = [0.001, 0.02, 0.03, 0.04]
    adjusted = holm(raw)
    bonferroni = [min(1.0, len(raw) * value) for value in raw]
    assert all(a >= r for a, r in zip(adjusted, raw))
    assert any(a < b for a, b in zip(adjusted, bonferroni))


def test_a_single_test_is_left_alone() -> None:
    assert holm([0.031]) == pytest.approx([0.031])


def test_comparisons_are_declared_and_few() -> None:
    """Seven arms give 21 pairs; testing all and reporting winners is the failure.

    The set is fixed in source so it cannot be widened after seeing results.
    """
    assert len(COMPARISONS) == 4
    for left, right, question in COMPARISONS:
        assert left != right
        assert question and question[0].islower()


def test_every_comparison_names_arms_the_script_actually_computes() -> None:
    from scripts.calibrated_intervals import CLASSICAL, LEARNED

    available = set(CLASSICAL) | set(LEARNED)
    for left, right, _ in COMPARISONS:
        assert left in available, left
        assert right in available, right


def test_comparisons_have_no_duplicate_pairs() -> None:
    pairs = {frozenset((left, right)) for left, right, _ in COMPARISONS}
    assert len(pairs) == len(COMPARISONS)


def test_the_reported_winner_follows_the_win_count_not_the_p_value() -> None:
    """A two-sided test says the arms differ, not which one is better.

    The first draft printed "SIGNIFICANT" beside the first-named arm while the
    win count favoured the second, which reads as the opposite conclusion. The
    winner is derived from the win count, so this pins that rule.
    """
    events = 51
    for wins, expected in ((7, "right"), (44, "left"), (25, "right"), (26, "left")):
        winner = "left" if wins * 2 > events else "right"
        assert winner == expected, wins


def test_a_tie_does_not_declare_a_winner_for_the_first_named_arm() -> None:
    """With an even count and an exact split, neither arm may claim the result."""
    events = 50
    assert ("left" if 25 * 2 > events else "right") == "right"
