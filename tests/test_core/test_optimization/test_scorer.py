from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from deepeval.optimizer.scorer import Scorer


class _ScoredMetric:
    def __init__(self, score):
        self.score = score

    def measure(self, test_case):
        return self.score

    async def a_measure(self, test_case):
        return self.score


@pytest.mark.asyncio
@pytest.mark.parametrize("scores, expected", [([1.0, 0.0], 0.5), ([], 0.0)])
async def test_score_one_averages_every_metric_instance(scores, expected):
    scorer = Scorer.__new__(Scorer)
    scorer.metrics = [_ScoredMetric(score) for score in scores]
    scorer.generate = Mock(return_value="actual")
    scorer.a_generate = AsyncMock(return_value="actual")
    scorer._golden_to_test_case = Mock(return_value=None)
    config = SimpleNamespace(prompts={})

    assert scorer._score_one(config, None) == pytest.approx(expected)
    assert await scorer._a_score_one(config, None) == pytest.approx(expected)
