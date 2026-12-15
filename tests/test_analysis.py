"""Intervals resample groups, the estimand subtracts shift, and null labels keep structure."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from autoresearch import Cases, analysis, nulls


def test_bootstrap_means_match_resampling_whole_groups_by_hand():
    values, groups = np.array([1.0, 2, 3, 10, 20]), np.array(["a", "a", "b", "c", "c"])
    samples = analysis.bootstrap_means(values, groups, seed=3, n_resamples=50)
    members = [values[groups == g] for g in "abc"]
    drawn = np.random.default_rng(3).integers(0, 3, size=(50, 3))
    assert samples == pytest.approx([np.concatenate([members[i] for i in row]).mean() for row in drawn])


def test_dependent_cases_widen_the_interval():
    rng = np.random.default_rng(0)
    level = np.repeat(rng.normal(size=40), 25)
    grouped = analysis.paired_difference(level, np.zeros(1000), np.repeat(np.arange(40), 25), seed=1)
    alone = analysis.paired_difference(level, np.zeros(1000), np.arange(1000), seed=1)
    assert grouped["upper"] - grouped["lower"] > 3 * (alone["upper"] - alone["lower"])


def test_one_group_has_no_interval():
    result = analysis.paired_difference(np.ones(5), np.zeros(5), np.zeros(5), seed=1)
    assert (result["difference"], result["lower"], result["upper"]) == (1.0, None, None)


def _part(selected, baseline, tag):
    n = 200
    noise = np.random.default_rng(len(tag)).normal(0, 0.01, n)
    return {"selected": selected + noise, "baseline": baseline + noise, "groups": np.array([f"{tag}{i // 4}" for i in range(n)])}


def test_the_estimand_is_zero_under_a_shift_that_moves_both_models_alike():
    result = analysis.difference_in_differences(_part(0.10, 0.15, "val"), _part(0.20, 0.25, "locked"), seed=1)
    assert result["estimand"] == pytest.approx(0, abs=1e-12)
    assert result["selected_change"] == pytest.approx(result["baseline_change"])


def test_the_estimand_is_positive_when_the_advantage_is_gone():
    result = analysis.difference_in_differences(_part(0.10, 0.15, "val"), _part(0.15, 0.15, "locked"), seed=1)
    assert result["estimand"] == pytest.approx(0.05) and result["lower"] > 0


def test_the_estimand_refuses_shared_groups():
    with pytest.raises(ValueError, match="both partitions"):
        analysis.difference_in_differences(_part(0.1, 0.2, "x"), _part(0.1, 0.2, "x"), seed=1)


def test_leave_one_group_out_names_the_group_the_result_rests_on():
    validation, locked = _part(0.1, 0.1, "val"), _part(0.1, 0.1, "locked")
    locked["selected"][locked["groups"] == "locked7"] += 5
    result = analysis.leave_one_group_out(validation, locked)
    assert result["most_influential"]["group"] == "locked7"
    keep = locked["groups"] != "locked7"
    without = analysis.difference_in_differences(validation, {k: v[keep] for k, v in locked.items()}, seed=1)
    assert result["most_influential"]["estimand_without"] == pytest.approx(without["estimand"])


# -------------------------------------------------------------- null labels


def _cases(n_groups=60):
    rng = np.random.default_rng(0)
    lengths = rng.integers(1, 9, n_groups)
    groups = np.repeat([f"g{i:02d}" for i in range(n_groups)], lengths)
    n = len(groups)
    # Outcomes are constant within a group: the strongest serial structure there is.
    y = np.repeat((rng.random(n_groups) < 0.4).astype(float), lengths)
    order = np.concatenate([np.arange(k) for k in lengths])
    shuffle = rng.permutation(n)
    strata = np.repeat(np.where(np.arange(n_groups) % 3 == 0, "a", "b"), lengths)
    return Cases(x=np.zeros((n, 1)), y=y[shuffle], groups=groups[shuffle], strata=strata[shuffle], order=order[shuffle])


def test_null_labels_keep_each_stratums_outcomes_and_differ_by_replicate():
    cases = _cases()
    first, again, second = (nulls.relabel(cases, k, "fit", 1).y for k in (0, 0, 1))
    assert np.array_equal(first, again) and not np.array_equal(first, second)
    assert not np.array_equal(first, nulls.relabel(cases, 0, "validation", 1).y)
    for stratum in "ab":
        assert first[cases.strata == stratum].sum() == cases.y[cases.strata == stratum].sum()


def test_null_labels_keep_serial_structure_within_groups():
    """Permuting cases would break runs of equal outcomes; moving sequences keeps nearly all of them."""
    cases = _cases()

    def changes(y):
        rows = np.lexsort((cases.order, cases.groups))
        same = cases.groups[rows][1:] == cases.groups[rows][:-1]
        return np.mean((np.diff(y[rows]) != 0)[same])

    null = np.mean([changes(nulls.relabel(cases, k, "fit", 1).y) for k in range(20)])
    shuffled = np.mean([changes(np.random.default_rng(k).permutation(cases.y)) for k in range(20)])
    assert changes(cases.y) == 0 and null < 0.4 * shuffled


def test_a_stratum_with_one_group_is_refused():
    cases = _cases()
    with pytest.raises(ValueError, match="holds one group"):
        nulls.relabel(replace(cases, strata=np.where(cases.groups == "g00", "alone", "rest")), 0, "fit", 1)


def test_a_group_level_feature_says_nothing_about_null_labels_when_groups_span_strata():
    """Each patient's first visit is at home clinic A or B, where rates differ, and the rest are at C."""
    rng = np.random.default_rng(0)
    home, visit = np.repeat(rng.integers(0, 2, 200), 6), np.tile(np.arange(6), 200)
    cases = Cases(x=np.zeros((1200, 1)), y=(rng.random(1200) < np.where(home == 1, 0.9, 0.1)).astype(float),
                  groups=np.repeat(np.arange(200), 6).astype(str), order=visit,
                  strata=np.where(visit == 0, np.where(home == 1, "A", "B"), "C"))
    gaps = []
    for k in range(20):
        null = nulls.relabel(cases, k, "fit", 1).y
        at_c = cases.strata == "C"
        gaps.append(null[at_c & (home == 1)].mean() - null[at_c & (home == 0)].mean())
        assert all(null[cases.strata == s].sum() == cases.y[cases.strata == s].sum() for s in "ABC")
    assert abs(np.mean(gaps)) < 0.05


def test_a_trend_within_groups_of_equal_size_does_not_survive_in_null_labels():
    """Every group has six visits and the event rate rises with each, as in a fixed-visit panel."""
    visit = np.tile(np.arange(6), 100)
    rate = 0.1 + 0.1 * visit
    y = (np.random.default_rng(0).random(600) < rate).astype(float)
    cases = Cases(x=visit[:, None].astype(float), y=y, groups=np.repeat(np.arange(100), 6).astype(str),
                  strata=np.full(600, "all"), order=visit)
    claims = 0
    for k in range(40):
        null = nulls.relabel(cases, k, "test", 1).y
        result = analysis.paired_difference((rate - null) ** 2, (y.mean() - null) ** 2, cases.groups, seed=k, n_resamples=500)
        claims += result["upper"] < 0
    assert claims <= 2, f"{claims} of 40 null replicates reward a feature that tracks the visit number"
