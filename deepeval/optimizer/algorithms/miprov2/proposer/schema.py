from typing import List, Union
from pydantic import BaseModel

from deepeval.prompt.api import PromptMessage


class DatasetSummarySchema(BaseModel):
    summary: str


class InstructionProposalSchema(BaseModel):
    thought_process: str
    revised_instruction: Union[str, List[PromptMessage]]
