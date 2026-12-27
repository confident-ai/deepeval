from typing import List, Union
from pydantic import BaseModel

from deepeval.prompt.api import PromptMessage


class GuidelineListSchema(BaseModel):
    guidelines: List[str]


class COPROProposalSchema(BaseModel):
    thought_process: str
    revised_prompt: Union[str, List[PromptMessage]]
