from abc import ABC, abstractmethod
from typing import Union, List, Dict, Tuple

from bencheval.models.base_model import BenchEvalBaseLLM
from bencheval.optimizer.scorer.base import BaseScorer
from bencheval.prompt.prompt import Prompt
from bencheval.dataset.golden import Golden, ConversationalGolden


class BaseAlgorithm(ABC):
    name: str
    optimizer_model: BenchEvalBaseLLM
    scorer: BaseScorer

    @abstractmethod
    def execute(
        self,
        prompt: Prompt,
        goldens: Union[List[Golden], List[ConversationalGolden]],
    ) -> Tuple[Prompt, Dict]:
        raise NotImplementedError

    @abstractmethod
    async def a_execute(
        self,
        prompt: Prompt,
        goldens: Union[List[Golden], List[ConversationalGolden]],
    ) -> Tuple[Prompt, Dict]:
        raise NotImplementedError
