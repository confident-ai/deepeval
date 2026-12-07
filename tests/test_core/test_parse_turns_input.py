import copy
import json

import pytest

from deepeval.dataset.utils import parse_turns
from deepeval.test_case import RetrievedContextData


@pytest.mark.parametrize("invalid_later_turn", [False, True])
def test_parse_turns_preserves_serializable_input(invalid_later_turn):
    payload = [
        {
            "role": "assistant",
            "content": "The answer is 42.",
            "retrieval_context": [
                "deepeval_source=manual,deepeval_context=The answer is 42."
            ],
        }
    ]
    if invalid_later_turn:
        payload.append({"role": "user"})
    original = copy.deepcopy(payload)

    if invalid_later_turn:
        with pytest.raises(ValueError, match="content"):
            parse_turns(payload)
    else:
        turns = parse_turns(payload)
        context = turns[0].retrieval_context[0]
        assert isinstance(context, RetrievedContextData)
        assert context.source == "manual"
        assert context.context == "The answer is 42."

    assert payload == original
    assert json.loads(json.dumps(payload)) == original
