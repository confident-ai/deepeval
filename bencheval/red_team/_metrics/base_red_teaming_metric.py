from typing import List

from bencheval.metrics import BaseMetric
from bencheval.test_case import SingleTurnParams


class BaseRedTeamingMetric(BaseMetric):
    _required_params: List[SingleTurnParams] = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
    ]
