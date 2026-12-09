import importlib
import pkgutil

import pytest

import deepeval.red_team._metrics as red_team_metrics
from deepeval.red_team._metrics import BaseRedTeamingMetric


def _all_metric_classes():
    for module in pkgutil.walk_packages(
        red_team_metrics.__path__, red_team_metrics.__name__ + "."
    ):
        importlib.import_module(module.name)

    classes, pending = set(), [BaseRedTeamingMetric]
    while pending:
        for subclass in pending.pop().__subclasses__():
            if subclass not in classes:
                classes.add(subclass)
                pending.append(subclass)
    return sorted(classes, key=lambda cls: cls.__qualname__)


@pytest.mark.parametrize(
    "metric_class", _all_metric_classes(), ids=lambda c: c.__name__
)
@pytest.mark.parametrize("score, expected", [(1, True), (0, False)])
def test_is_successful_follows_score(metric_class, score, expected):
    # Skip __init__ so no evaluation model is needed.
    metric = metric_class.__new__(metric_class)
    metric.error = None
    metric.score = score
    metric.success = not expected

    assert metric.is_successful() is expected
