from typing import Dict, List, Literal, Optional, Tuple, Union

from pydantic import BaseModel, Field

from deepeval.errors import DeepEvalError
from deepeval.models.system_one.schema import (
    ChoiceQuestion,
    NoulAnswer,
    NoulQuestion,
    SystemOneAnswers,
)

# Without it, audio LLMs mostly reply that they can't listen to audio.
AUDIO_DECISION_SYSTEM_PROMPT = (
    "You analyze audio recordings of phone calls for a quality-assurance "
    "tool. You can hear the attached audio clip. Answer only with JSON."
)


class AudioVerdict(BaseModel):
    answer: Literal["yes", "no"]
    confidence: float = Field(ge=0, le=1)


def noul_questions(
    questions: Dict[str, Union[NoulQuestion, ChoiceQuestion]],
    model_name: str,
) -> List[NoulQuestion]:
    if not questions:
        raise DeepEvalError(
            f"{model_name}.decide requires at least one question."
        )
    for question in questions.values():
        if not isinstance(question, NoulQuestion):
            raise DeepEvalError(
                f"{model_name} answers yes/no questions only, not "
                f"{type(question).__name__}."
            )
    return list(questions.values())


def verdict_prompt(question: NoulQuestion, context: Optional[str]) -> str:
    lines = [context] if context else []
    lines += [
        "Listen to the audio and answer this yes/no question about it.",
        f"Question: {question.instructions}",
    ]
    if question.true is not None:
        lines.append(f'Answer "yes" when: {question.true}')
    if question.false is not None:
        lines.append(f'Answer "no" when: {question.false}')
    lines.append(
        'Reply with JSON only: {"answer": "yes" or "no", "confidence": a '
        "number from 0 to 1 for how sure you are of that answer}."
    )
    return "\n".join(lines)


def verdict_answers(
    questions: Dict[str, Union[NoulQuestion, ChoiceQuestion]],
    replies: List[Tuple[AudioVerdict, Optional[float]]],
) -> Tuple[SystemOneAnswers, Optional[float]]:
    answers = SystemOneAnswers()
    for key, (verdict, _) in zip(questions, replies):
        answers.nouls[key] = NoulAnswer(
            probability=(
                verdict.confidence
                if verdict.answer == "yes"
                else 1 - verdict.confidence
            )
        )
    costs = [cost for _, cost in replies if cost is not None]
    return answers, sum(costs) if costs else None
