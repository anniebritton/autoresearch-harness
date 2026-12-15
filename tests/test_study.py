"""A study is refused when its choices or its data would invalidate the result."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from conftest import toy_load

from autoresearch import Cases, absolute_error, log_loss, squared_error
from autoresearch.study import LockedPartitionError, check_disjoint, fingerprint, load_cases, reference_predictions


def test_a_locked_partition_is_not_loaded_without_an_unlock(make_study):
    asked = []

    def load(partition):
        asked.append(partition)
        return toy_load(partition)

    study = make_study(load=load)
    with pytest.raises(LockedPartitionError):
        load_cases(study, "test")
    assert asked == [], "the user's loader must not even be called"


@pytest.mark.parametrize("change, message", [
    ({"name": "Bad Name"}, "lowercase"),
    ({"locked": ()}, "at least one locked"),
    ({"locked": ("validation",)}, "at least one locked"),
    ({"not_before": {"later": "2030-01-01T00:00:00Z"}}, "not a locked partition"),
    ({"not_before": {"test": "2030-01-01"}}, "does not match"),
    ({"features": {"a/b": "", "c": ""}}, "slash"),
    ({"history": "all"}, "history"),
    ({"patience": 0}, "at least 1"),
])
def test_invalid_choices_are_refused(make_study, change, message):
    with pytest.raises(ValueError, match=message):
        make_study(**change)


@pytest.mark.parametrize("change, message", [
    (lambda c: replace(c, x=c.x[:, :1]), "x has shape"),
    (lambda c: replace(c, y=np.where(c.y > 0, np.nan, 0)), "missing or infinite"),
    (lambda c: replace(c, y=c.y * 2), "0 and 1"),
    (lambda c: replace(c, x=np.column_stack([c.x[:, 0], np.full(len(c.y), np.nan)])), "no observed value in b"),
    (lambda c: replace(c, groups=c.groups[:-1]), "groups must have one entry"),
    (lambda c: replace(c, groups=np.where(np.arange(120) < 5, None, c.groups)), "missing value in groups"),
])
def test_invalid_data_is_refused(make_study, change, message):
    with pytest.raises(ValueError, match=message):
        load_cases(make_study(load=lambda p: change(toy_load(p))), "fit")


def test_partitions_sharing_a_group_are_refused():
    fit, validation = toy_load("fit"), toy_load("validation")
    check_disjoint(fit=fit, validation=validation)
    with pytest.raises(ValueError, match="both fit and validation"):
        check_disjoint(fit=fit, validation=replace(validation, groups=np.where(np.arange(120) < 3, "fit7", validation.groups)))


def test_undeclared_groups_make_every_case_its_own(make_study):
    study = make_study(load=lambda p: replace(toy_load(p), groups=None, strata=None, order=None))
    fit, validation = load_cases(study, "fit"), load_cases(study, "validation")
    assert len(np.unique(fit.groups)) == len(fit)
    check_disjoint(fit=fit, validation=validation)


def test_the_reference_is_the_best_constant_of_each_stratum(make_study):
    fit = Cases(x=np.zeros((5, 1)), y=np.array([0., 1, 9, 4, 4]), strata=np.array(["a", "a", "a", "b", "b"]))
    target = Cases(x=np.zeros((3, 1)), y=np.zeros(3), strata=np.array(["a", "b", "new"]))
    assert reference_predictions(make_study(metric=squared_error), fit, target) == pytest.approx([10 / 3, 4, 3.6])
    assert reference_predictions(make_study(metric=absolute_error), fit, target) == pytest.approx([1, 4, 4])


def test_log_loss_is_finite_at_a_certain_wrong_prediction():
    assert np.isfinite(log_loss.losses(np.array([1.0, 0.0]), np.array([0.0, 1.0]))).all()


def test_the_fingerprint_changes_with_any_array(make_study):
    cases = load_cases(make_study(), "fit")
    seen = {fingerprint(cases), fingerprint(replace(cases, y=1 - cases.y)), fingerprint(replace(cases, x=cases.x + 1)),
            fingerprint(replace(cases, groups=cases.groups[::-1]))}
    assert len(seen) == 4


def test_a_group_number_is_the_same_group_as_an_integer_or_a_float(make_study):
    number = {"fit": np.repeat(np.arange(40), 3), "validation": np.repeat(np.arange(40.0), 3)}
    study = make_study(load=lambda p: replace(toy_load(p), groups=number[p]))
    with pytest.raises(ValueError, match="both fit and validation"):
        check_disjoint(fit=load_cases(study, "fit"), validation=load_cases(study, "validation"))


def test_order_may_be_dates_but_not_missing(make_study):
    days = np.datetime64("2020-01-01") + np.arange(120)[::-1]
    for order in (days, days.astype(object)):
        assert load_cases(make_study(load=lambda p: replace(toy_load(p), order=order)), "fit").order[0] == 119
    with pytest.raises(ValueError, match="order holds missing"):
        load_cases(make_study(load=lambda p: replace(toy_load(p), order=np.full(120, np.nan))), "fit")
