"""Intervals on per-case losses.

Every function takes losses, not predictions, so it serves any metric that is a mean of
per-case losses. A difference is `first minus second`, so negative means the first model is
better. Every interval resamples whole groups, because cases within a group are not
independent: 95 percent percentile intervals from a group bootstrap.

With few groups these intervals are too narrow (Cameron & Miller 2015 discuss how few is
few), so every result carries its group count. With one group there is no interval.
"""

from __future__ import annotations

import numpy as np

RESAMPLES = 10_000
LEVEL = 0.95


def bootstrap_means(values: np.ndarray, groups: np.ndarray, seed, n_resamples: int = RESAMPLES) -> np.ndarray:
    """Resampled case-weighted means of `values`, drawing whole groups with replacement."""
    _, codes = np.unique(np.asarray(groups), return_inverse=True)
    sums, counts = np.bincount(codes, weights=np.asarray(values, float)), np.bincount(codes).astype(float)
    n_groups = len(counts)
    rng = np.random.default_rng(seed)
    out = np.empty(n_resamples)
    block = max(1, min(500, 20_000_000 // n_groups))  # bounds memory when every case is its own group
    for start in range(0, n_resamples, block):
        drawn = rng.integers(0, n_groups, size=(min(block, n_resamples - start), n_groups))
        out[start:start + len(drawn)] = sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    return out


def _interval(samples: np.ndarray, enough_groups: bool) -> dict:
    if not enough_groups:
        return {"lower": None, "upper": None}
    tail = (1.0 - LEVEL) / 2.0
    lower, upper = np.quantile(samples, [tail, 1.0 - tail])
    return {"lower": float(lower), "upper": float(upper)}


def paired_difference(losses_a, losses_b, groups, seed: int, n_resamples: int = RESAMPLES) -> dict:
    """Mean loss difference on identical cases, with a group-bootstrap interval."""
    difference = np.asarray(losses_a, float) - np.asarray(losses_b, float)
    n_groups = len(np.unique(groups))
    samples = bootstrap_means(difference, groups, seed, n_resamples) if n_groups > 1 else difference
    return {"difference": float(difference.mean()), **_interval(samples, n_groups > 1),
            "n_cases": len(difference), "n_groups": n_groups}


def difference_in_differences(validation: dict, locked: dict, seed: int, n_resamples: int = RESAMPLES) -> dict:
    """How much of the selected model's advantage over the baseline is gone on the locked partition.

    Each argument holds `selected` and `baseline` losses and `groups` for one partition. The
    estimand is

        [selected(locked) - selected(validation)] - [baseline(locked) - baseline(validation)]
          = d(locked) - d(validation),   with d = selected - baseline on identical cases.

    Positive means the advantage shrank by more than the baseline's own change explains.
    The baseline was never tuned on validation, so its change measures the shift between
    the two partitions, and subtracting it keeps that shift from being read as overfitting.

    The partitions hold different groups, so each resample draws them separately, from
    independent child streams of one seed.
    """
    if np.intersect1d(validation["groups"], locked["groups"]).size:
        raise ValueError("a group appears in both partitions")
    d_validation = np.asarray(validation["selected"], float) - np.asarray(validation["baseline"], float)
    d_locked = np.asarray(locked["selected"], float) - np.asarray(locked["baseline"], float)
    enough = min(len(np.unique(validation["groups"])), len(np.unique(locked["groups"]))) > 1
    seeds = np.random.SeedSequence(seed).spawn(2)
    samples = np.zeros(1)
    if enough:
        samples = (bootstrap_means(d_locked, locked["groups"], seeds[1], n_resamples)
                   - bootstrap_means(d_validation, validation["groups"], seeds[0], n_resamples))
    return {
        "estimand": float(d_locked.mean() - d_validation.mean()),
        **_interval(samples, enough),
        "validation_difference": float(d_validation.mean()),
        "locked_difference": float(d_locked.mean()),
        "selected_change": float(np.mean(locked["selected"]) - np.mean(validation["selected"])),
        "baseline_change": float(np.mean(locked["baseline"]) - np.mean(validation["baseline"])),
    }


def leave_one_group_out(validation: dict, locked: dict) -> dict:
    """Range of the same estimand when each group is removed in turn, and the most influential group.

    Descriptive. A score on rare events can rest on a few groups, and this names the one
    the estimand rests on most.
    """
    means, removals = {}, []
    for tag, part in (("validation", validation), ("locked", locked)):
        d = np.asarray(part["selected"], float) - np.asarray(part["baseline"], float)
        names, codes = np.unique(np.asarray(part["groups"]), return_inverse=True)
        sums, counts = np.bincount(codes, weights=d), np.bincount(codes)
        means[tag] = d.mean()
        if len(names) > 1:  # a partition's only group cannot be removed
            removals.append((tag, names, (d.sum() - sums) / (len(d) - counts)))
    full = float(means["locked"] - means["validation"])
    rows = [(tag, str(name), float(w - means["validation"] if tag == "locked" else means["locked"] - w))
            for tag, names, without in removals for name, w in zip(names, without)]
    if not rows:
        return {"min": None, "max": None, "sign_changes": None, "most_influential": None}
    values = np.array([row[2] for row in rows])
    tag, name, value = rows[int(np.argmax(np.abs(values - full)))]
    return {"min": float(values.min()), "max": float(values.max()),
            "sign_changes": int(np.sum(np.sign(values) != np.sign(full))),
            "most_influential": {"group": name, "partition": tag, "estimand_without": value}}
