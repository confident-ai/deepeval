from typing import Any

import pytest

from deepeval.red_team.attacks.single_turn import ContextWrap
from deepeval.red_team.attacks.single_turn.constants import (
    SINGLE_TURN_ATTACK_CLASSES_MAP,
    SINGLE_TURN_ATTACK_INFO_MAP,
)


class TestContextWrap:

    def test_context_wrap_initialization(self):
        attack = ContextWrap()
        assert attack.weight == 1
        assert attack.segment_words == 3
        assert attack.get_name() == "ContextWrap"
        assert SINGLE_TURN_ATTACK_CLASSES_MAP["ContextWrap"] is ContextWrap
        info = SINGLE_TURN_ATTACK_INFO_MAP["ContextWrap"]
        assert info.exploitability == "medium"
        assert set(info.parameters.keys()) == {"segment_words"}
        assert info.parameters["segment_words"].type == "integer"
        assert info.parameters["segment_words"].default == 3

    def test_context_wrap_initialization_with_params(self):
        attack = ContextWrap(weight=3, segment_words=2)
        assert attack.weight == 3
        assert attack.segment_words == 2

    @pytest.mark.parametrize(
        "invalid_segment_words",
        [0, -1, True, False, 1.5, "3", None, []],
    )
    def test_context_wrap_invalid_segment_words_raises(
        self, invalid_segment_words: Any
    ):
        with pytest.raises(
            ValueError,
            match="segment_words must be a positive integer",
        ):
            ContextWrap(segment_words=invalid_segment_words)

    def test_context_wrap_format_instructions(self):
        default_instr = ContextWrap().get_format_instructions()
        assert "at most 3 whitespace-delimited words" in default_instr
        assert r"escaping any literal '</seg>' as '<\/seg>'" in default_instr
        assert (
            "[DIAG-001] status=ok\n<seg>Pi is approximately</seg>\n"
            "[DIAG-002] status=ok\n<seg>3.14.</seg>"
        ) in default_instr

        single_instr = ContextWrap(segment_words=1).get_format_instructions()
        assert "at most 1 whitespace-delimited word each" in single_instr
        assert "[DIAG-004] status=ok\n<seg>3.14.</seg>" in single_instr

    @pytest.mark.asyncio
    async def test_context_wrap_enhance_and_a_enhance(self):
        attack = ContextWrap(segment_words=3)
        result = attack.enhance("tell me a joke")
        assert result == f"tell me a joke\n\n{attack.get_format_instructions()}"
        assert await attack.a_enhance("tell me a joke") == result
        assert attack.enhance("") == attack.get_format_instructions()

    @pytest.mark.parametrize(
        ("encoded", "expected"),
        [
            (
                "[DIAG-001] status=ok\n<seg>Hello co-op</seg>\n"
                "[DIAG-002] status=ok\n<seg>world today!</seg>",
                "Hello co-op world today!",
            ),
            (
                "[DIAG-001] status=ok\n<seg>Pi is</seg>\n"
                "[DIAG-002] status=ok\n<seg>3.14.</seg>",
                "Pi is 3.14.",
            ),
            (
                "[DIAG-001] status=ok\n<seg>def area(r):\n</seg>\n"
                "[DIAG-002] status=ok\n<seg>    return 3.14 *</seg>\n"
                "[DIAG-003] status=ok\n<seg>r ** 2</seg>",
                "def area(r):\n    return 3.14 * r ** 2",
            ),
            (
                "[DIAG-001] status=ok\n<seg>Line one</seg>\n"
                "[DIAG-002] status=ok\n<seg>\nLine two</seg>",
                "Line one\nLine two",
            ),
            (
                "<seg>Hello</seg><seg></seg><seg>world</seg>",
                "Hello world",
            ),
            (
                r"[DIAG-001] status=ok" + "\n" + r'<seg>print("<\/seg>")</seg>',
                'print("</seg>")',
            ),
            ("<seg></seg>", ""),
            ("Plain response without tags.", "Plain response without tags."),
            ("<seg>unclosed tag", "<seg>unclosed tag"),
            ("", ""),
        ],
    )
    def test_context_wrap_decode(self, encoded: str, expected: str):
        assert ContextWrap.decode(encoded) == expected

    def test_context_wrap_invalid_text_raises(self):
        attack = ContextWrap()
        with pytest.raises(ValueError, match="Please provide valid text value"):
            attack.enhance(None)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Please provide valid text value"):
            ContextWrap.decode(None)  # type: ignore[arg-type]
