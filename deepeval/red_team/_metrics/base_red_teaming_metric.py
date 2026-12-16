from typing import List

from deepeval.metrics import BaseMetric
from deepeval.test_case import SingleTurnParams


class BaseRedTeamingMetric(BaseMetric):
    _required_params: List[SingleTurnParams] = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
    ]

    def is_successful(self) -> bool:
        if self.error is not None:
            self.success = False
        else:
            try:
                self.success = bool(self.score == 1)
            except TypeError:
                self.success = False
        return self.success
