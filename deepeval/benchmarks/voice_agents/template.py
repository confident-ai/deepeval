from typing import Dict

NEXT_LINE = "next"


class VoiceAgentsTemplate:

    @staticmethod
    def pick_short_answer(
        agent_said: str, next_line: str, short_answers: Dict[str, str]
    ) -> str:
        answers = "\n".join(
            f'- {key}: "{text}"' for key, text in short_answers.items()
        )
        return f"""You are deciding what a caller says next on a phone call with a voice agent. The caller can only say lines that were recorded in advance.

The agent just said:
"{agent_said}"

The caller's next recorded line is:
"{next_line}"

Short answers the caller can say first:
{answers}

If the agent asked the caller a direct question that has to be answered before the next line makes sense, pick the short answer that fits best. Otherwise pick "{NEXT_LINE}". When unsure, pick "{NEXT_LINE}".

Return JSON with one key, "choice", holding a short answer's key or "{NEXT_LINE}".

JSON:
"""
