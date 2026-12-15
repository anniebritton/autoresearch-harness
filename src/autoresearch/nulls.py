"""Null labels: outcomes that carry no relation to the features.

A null replicate reassigns outcomes between groups of the same stratum, within one
partition. A search run on null labels has nothing to find, so a selected candidate that
appears to beat the reference on the locked partition's null labels is a false claim. The
rate of such claims over replicates measures the whole procedure, search included.

Cases within a group depend on each other, so they are never permuted individually. In
each stratum every group's outcome sequence is rotated by a random offset, the sequences
are concatenated in random order, and the result is cut into consecutive pieces of the
receiving groups' lengths (after the exchangeability blocks of Winkler et al. 2014). Each
stratum's outcomes are preserved exactly, and serial structure is kept within each piece.
Without the rotation, groups of equal length would pass each outcome to the same position
in another group, and any trend over `order` would remain for a feature to predict. A group with cases in several strata gives and receives in each
separately. When every case is its own group this is an ordinary permutation within strata.

A stratum is a safe place to stop the exchange only because the reference forecast already
conditions on it. Stratifying on something the features predict and the reference ignores
would leave a signal to find.
"""

from __future__ import annotations

import zlib
from dataclasses import replace

import numpy as np

from autoresearch.study import Cases


def relabel(cases: Cases, replicate: int, partition: str, seed: int) -> Cases:
    """The same cases with null replicate `replicate` of their outcomes."""
    if replicate < 0:
        raise ValueError("a null replicate is a non-negative integer")
    rng = np.random.default_rng([seed, replicate, zlib.crc32(partition.encode())])
    y = np.empty(len(cases))
    for name in np.unique(cases.strata):
        members = np.flatnonzero(cases.strata == name)
        # This stratum's rows by group, and within a group by `order`.
        received = members[np.lexsort((cases.order[members], cases.groups[members]))]
        _, starts = np.unique(cases.groups[received], return_index=True)
        if len(starts) < 2:
            raise ValueError(f"{partition}: stratum {name!r} holds one group; its outcomes cannot be reassigned")
        sequences = np.split(received, starts[1:])
        donated = np.concatenate([np.roll(sequences[i], rng.integers(len(sequences[i])))
                                  for i in rng.permutation(len(sequences))])
        y[received] = cases.y[donated]
    return replace(cases, y=y)
