"""Example: will a machine fail within its next readings? Synthetic, grouped, binary.

Each machine contributes a run of readings, so its cases depend on each other: the machine
is the group. Machines sit at two sites with different failure rates: the site is the
stratum. The test machines run slightly hotter, so the two partitions differ for reasons
that have nothing to do with the search. All of it is generated here from a fixed seed.
"""

from pathlib import Path

import numpy as np

from autoresearch import Cases, Study, brier

FEATURES = {
    "temperature": "bearing temperature at the reading, degrees C",
    "vibration": "root-mean-square vibration at the reading, mm/s",
    "load": "load at the reading, as a fraction of rated load",
    "age": "machine age at the reading, years",
    "humidity": "relative humidity in the room at the reading, percent",
}
MACHINES = {"fit": 240, "validation": 120, "test": 120}


def load(partition: str) -> Cases:
    rng = np.random.default_rng([7, list(MACHINES).index(partition)])
    rows, outcomes, groups, strata, order = [], [], [], [], []
    for machine in range(MACHINES[partition]):
        site = "north" if rng.random() < 0.6 else "south"
        age, wear = rng.uniform(0, 12), rng.normal()
        for reading in range(int(rng.integers(5, 15))):
            load_ = rng.uniform(0.3, 1.1)
            temperature = 55 + 18 * load_ + 4 * wear + rng.normal(0, 3) + (2 if partition == "test" else 0)
            vibration = np.exp(0.4 + 0.25 * wear + 0.04 * age + rng.normal(0, 0.2))
            stress = max(0.0, temperature - 72) / 6 * (vibration > 2)
            logit = -3.2 + 1.3 * stress + 0.12 * age + (0.8 if site == "south" else 0)
            rows.append([temperature, vibration if rng.random() > 0.05 else np.nan, load_, age, rng.uniform(20, 80)])
            outcomes.append(float(rng.random() < 1 / (1 + np.exp(-logit))))
            groups.append(f"{partition}-{machine:03d}")
            strata.append(site)
            order.append(reading)
    return Cases(x=np.array(rows), y=np.array(outcomes), groups=groups, strata=strata, order=order)


study = Study(
    name="example-clustered",
    target="the probability that a machine fails within its next ten readings",
    features=FEATURES,
    load=load,
    metric=brier,
    baseline=Path(__file__).parent / "baseline.py",
)
