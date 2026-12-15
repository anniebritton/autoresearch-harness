"""Example: disease progression one year after baseline. Real data, ungrouped, continuous.

scikit-learn's bundled diabetes data (Efron et al. 2004): 442 patients, one case each, so
no groups are declared. The split is random with a fixed seed, because the data carry no
date or site to split on. A random split tests only for overfitting to the validation
patients, not for change over time or place.
"""

from pathlib import Path

import numpy as np
from sklearn.datasets import load_diabetes

from autoresearch import Cases, Study, squared_error

FEATURES = {
    "age": "age in years", "sex": "sex, coded 1 or 2", "bmi": "body mass index",
    "bp": "average blood pressure", "s1": "total serum cholesterol", "s2": "low-density lipoproteins",
    "s3": "high-density lipoproteins", "s4": "total cholesterol divided by HDL",
    "s5": "log of serum triglycerides level", "s6": "blood sugar level",
}
BOUNDS = {"fit": (0, 222), "validation": (222, 332), "test": (332, 442)}


def load(partition: str) -> Cases:
    data = load_diabetes(scaled=False)
    start, stop = BOUNDS[partition]
    rows = np.random.default_rng(0).permutation(len(data.target))[start:stop]
    return Cases(x=data.data[rows], y=data.target[rows])


study = Study(
    name="example-diabetes",
    target="a quantitative measure of diabetes progression one year after baseline (larger is worse)",
    features=FEATURES,
    load=load,
    metric=squared_error,
    baseline=Path(__file__).parent / "baseline.py",
)
