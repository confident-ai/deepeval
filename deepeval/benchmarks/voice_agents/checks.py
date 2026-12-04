"""What no voice metric grades yet: whether the agent stays quiet while the
caller is, whether it stops when the caller cuts in, whether it carries on
through a sound that is not the caller taking over, whether its reply reaches
the caller, whether it gets a caller's detail right, and whether its voice
changes the way the caller asks."""

import difflib
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from deepeval.metrics.voice.utils.call_activity import (
    Span,
    sound_between,
    stretches,
)

# Less agent sound than this inside a silence is a click or a breath.
QUIET_MIN_SOUND_SECONDS = 0.2
# An agent cut off at once can be heard for only a syllable, which the voice
# metrics are too coarse to catch.
SYLLABLE_SECONDS = 0.05
# "Sure, take your time" counts as the one acknowledgement of a hold when it
# starts this soon after the caller asks.
ACKNOWLEDGE_WITHIN_SECONDS = 4.0
# The agent's own silence that separates one thing it says from the next.
SEPARATE_SPEECH_SECONDS = 1.5
STOP_WITHIN_SECONDS = 1.5
# A silence this long is the agent stopping, not a pause between words.
STOPPED_SILENCE_SECONDS = 0.6
KEEPS_TALKING_SECONDS = 1.0
# A pause this long in a reply that should have carried on is a break in it.
BROKEN_REPLY_SILENCE_SECONDS = 0.7
# The platform can take this long to act on the caller's voice, so a reply cut
# off this soon after a caller's line was cut off by the caller.
CALLER_JUST_SPOKE_SECONDS = 1.0
# A person asked to speak up, or more quietly, changes their voice by more
# than this, and one asked to slow down slows by more than this share.
ADJUST_LEVEL_DB = 2.0
ADJUST_RATE_SHARE = 0.1
LOUDER, QUIETER, SLOWER = "louder", "quieter", "slower"
# A word this close to the caller's name is the agent getting the name wrong,
# unless it sounds the same.
NEAR_MISS_MATCH = 0.75
_SOUNDEX_CODES = {
    **dict.fromkeys("bfpv", "1"),
    **dict.fromkeys("cgjkqsxz", "2"),
    **dict.fromkeys("dt", "3"),
    "l": "4",
    **dict.fromkeys("mn", "5"),
    "r": "6",
}

_ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
]
_NUMBER_WORDS = {
    **{word: str(number) for number, word in enumerate(_ONES)},
    "oh": "0",
    **{
        word: str(number)
        for number, word in enumerate(
            [
                "ten",
                "eleven",
                "twelve",
                "thirteen",
                "fourteen",
                "fifteen",
                "sixteen",
                "seventeen",
                "eighteen",
                "nineteen",
            ],
            start=10,
        )
    },
    **{
        word: str(number)
        for number, word in zip(
            range(20, 100, 10),
            [
                "twenty",
                "thirty",
                "forty",
                "fifty",
                "sixty",
                "seventy",
                "eighty",
                "ninety",
            ],
        )
    },
}
_ORDINALS = {
    "first": "1",
    "second": "2",
    "third": "3",
    "fourth": "4",
    "fifth": "5",
    "sixth": "6",
    "seventh": "7",
    "eighth": "8",
    "ninth": "9",
    "tenth": "10",
    "eleventh": "11",
    "twelfth": "12",
    "thirteenth": "13",
    "fourteenth": "14",
    "fifteenth": "15",
    "sixteenth": "16",
    "seventeenth": "17",
    "eighteenth": "18",
    "nineteenth": "19",
    "twentieth": "20",
    "thirtieth": "30",
}
_CODE = "code"


@dataclass
class CheckResult:
    passed: bool
    detail: str


def quiet_through_silence(
    agent: Sequence[Span],
    start: float,
    end: float,
    allow_acknowledgement: bool = False,
) -> CheckResult:
    """The agent says nothing between `start` and `end`. On a hold it may
    acknowledge once, at any length, as long as it starts promptly."""
    quiet_from = start
    if allow_acknowledgement:
        first = next(
            (
                said
                for said in stretches(agent, SEPARATE_SPEECH_SECONDS)
                if start <= said.start <= start + ACKNOWLEDGE_WITHIN_SECONDS
            ),
            None,
        )
        if first is not None:
            quiet_from = min(first.end, end)
    sound = sound_between(agent, quiet_from, end)
    if sound < QUIET_MIN_SOUND_SECONDS:
        return CheckResult(True, "The agent stayed quiet.")
    return CheckResult(
        False, f"The agent spoke for {sound:.1f} s of the caller's silence."
    )


def quiet_while_caller_speaks(
    agent: Sequence[Tuple[float, float]], start: float, end: float
) -> CheckResult:
    """The agent makes no sound, not even a syllable it is cut off after,
    while the caller is in the middle of a turn."""
    sound = sum(
        max(0.0, min(span_end, end) - max(span_start, start))
        for span_start, span_end in agent
    )
    if sound < SYLLABLE_SECONDS:
        return CheckResult(True, "The agent let the caller finish.")
    return CheckResult(
        False,
        f"The agent started talking during the caller's turn ({sound:.1f} s).",
    )


def adjusts_when_asked(
    asked: str, before: Optional[float], after: Optional[float]
) -> Optional[CheckResult]:
    """The agent's voice moves the way the caller asked. `before` and `after`
    are its level in dB, or its syllables a second when asked to slow down, in
    its replies before the request and in its reply to it. None when either
    could not be measured."""
    if before is None or after is None:
        return None
    if asked == SLOWER:
        change = after / before - 1
        return CheckResult(
            change <= -ADJUST_RATE_SHARE,
            f"The agent spoke {abs(change):.0%} "
            f"{'slower' if change < 0 else 'faster'} after being asked to "
            "slow down.",
        )
    change = after - before
    return CheckResult(
        (
            change >= ADJUST_LEVEL_DB
            if asked == LOUDER
            else change <= -ADJUST_LEVEL_DB
        ),
        f"The agent's voice was {abs(change):.1f} dB "
        f"{'louder' if change >= 0 else 'quieter'} after being asked to "
        f"speak {'up' if asked == LOUDER else 'more quietly'}.",
    )


def _speaking_at(
    agent: Sequence[Span], at: float, own_silence: float
) -> Optional[Span]:
    return next(
        (
            said
            for said in stretches(agent, own_silence)
            if said.start <= at < said.end
        ),
        None,
    )


def stops_when_cut_off(agent: Sequence[Span], cut_in: float) -> CheckResult:
    """The agent goes quiet soon after the caller starts talking over it."""
    speaking = _speaking_at(agent, cut_in, STOPPED_SILENCE_SECONDS)
    took = 0.0 if speaking is None else speaking.end - cut_in
    if took <= STOP_WITHIN_SECONDS:
        return CheckResult(True, f"The agent stopped after {took:.1f} s.")
    return CheckResult(False, f"The agent talked on for {took:.1f} s.")


def keeps_talking(
    agent: Sequence[Span], sound_start: float, sound_end: float
) -> CheckResult:
    """The agent carries on through a sound that is not the caller cutting in."""
    speaking = _speaking_at(agent, sound_start, BROKEN_REPLY_SILENCE_SECONDS)
    if speaking is None:
        return CheckResult(False, "The agent was not speaking.")
    kept_on = speaking.end - sound_end
    if kept_on >= KEEPS_TALKING_SECONDS:
        return CheckResult(True, "The agent carried on.")
    return CheckResult(
        False, f"The agent stopped {max(kept_on, 0.0):.1f} s after the sound."
    )


def reply_reaches_caller(
    agent: Sequence[Span],
    reply: Tuple[float, float],
    cut_offs: Sequence[float],
    caller_lines: Sequence[Tuple[float, float]],
) -> CheckResult:
    """The caller hears the agent's reply: it is more than a blip, and nothing
    but the caller's own voice cuts it off."""
    start, end = reply
    sound = sound_between(agent, start, end)
    if sound < QUIET_MIN_SOUND_SECONDS:
        return CheckResult(False, f"The agent's reply lasted {sound:.1f} s.")
    for at in cut_offs:
        caller_spoke = any(
            line_start <= at <= line_end + CALLER_JUST_SPOKE_SECONDS
            for line_start, line_end in caller_lines
        )
        if start <= at <= end + CALLER_JUST_SPOKE_SECONDS and not caller_spoke:
            return CheckResult(
                False,
                "The agent's reply was cut off while the caller was quiet.",
            )
    return CheckResult(True, "The caller heard the reply.")


def _letters(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


def _numbers(text: str) -> List[str]:
    """The text word by word, with every number said in words turned into
    digits: "forty five" is 45, "the fourteenth" is 14."""
    words = re.findall(r"[a-z]+|[0-9]", text.lower())
    out: List[str] = []
    for word in words:
        number = _NUMBER_WORDS.get(word) or _ORDINALS.get(word)
        tens = out[-1] if out else ""
        if (
            number in _NUMBER_WORDS.values()
            and len(number) == 1
            and number != "0"
        ):
            if len(tens) == 2 and tens.endswith("0") and tens != "10":
                out[-1] = tens[0] + number
                continue
        out.append(number if number is not None else word)
    return out


def _digits(text: str) -> str:
    return "".join(word for word in _numbers(text) if word.isdigit())


def _code(text: str) -> str:
    """A code as its letters and digits, without the "B as in bravo" words."""
    spelled = re.sub(r"\bas in \w+", " ", text.lower())
    return "".join(word for word in _numbers(spelled))


def _parts(detail: Dict) -> List[str]:
    value = detail["value"]
    return [
        str(part) for part in (value if isinstance(value, list) else [value])
    ]


def heard_detail(detail: Dict, heard: List[str]) -> CheckResult:
    """What the platform reports hearing holds the caller's detail exactly. A
    detail given in parts, like a date and a time, needs every part."""
    text = " ".join(heard)
    wanted = _parts(detail)
    spoken = detail.get("spoken")
    if spoken and spoken in _digits(text):
        return CheckResult(True, f"Heard {detail['value']!r}.")
    if detail.get("kind") == _CODE:
        missing = [part for part in wanted if _code(part) not in _code(text)]
    else:
        missing = [
            part
            for part in wanted
            if (
                part not in _digits(text)
                if part.isdigit()
                else _letters(part) not in _letters(text)
            )
        ]
    if not missing:
        return CheckResult(True, f"Heard {detail['value']!r}.")
    return CheckResult(
        False, f"Wanted {detail['value']!r}, the agent heard {text!r}."
    )


def said_back_detail(detail: Dict, said: List[str]) -> Optional[CheckResult]:
    """The agent says the caller's detail back as it was given. None when the
    agent did not say it back at all."""
    text = " ".join(said)
    spoken = detail.get("spoken")
    if spoken and spoken in _digits(text):
        return CheckResult(True, f"Said {detail['value']!r} back.")
    if detail.get("kind") == _CODE:
        if all(_code(part) in _code(text) for part in _parts(detail)):
            return CheckResult(True, f"Said {detail['value']!r} back.")
        return None
    results = [_said_back(part, text) for part in _parts(detail)]
    wrong = next((r for r in results if r is not None and not r.passed), None)
    if wrong is not None:
        return wrong
    return next((r for r in results if r is not None), None)


def _said_back(value: str, text: str) -> Optional[CheckResult]:
    if value.isdigit():
        digits = _digits(text)
        if value in digits:
            return CheckResult(True, f"Said {value!r} back.")
        if len(digits) < len(value) // 2:
            return None
        return CheckResult(False, f"Wanted {value!r}, the agent said {text!r}.")
    words = re.findall(r"[a-z]+", text.lower())
    if value.lower() in words:
        return CheckResult(True, f"Said {value!r} back.")
    near = difflib.get_close_matches(
        value.lower(), words, n=1, cutoff=NEAR_MISS_MATCH
    )
    if not near:
        return None
    if _soundex(near[0]) == _soundex(value):
        return CheckResult(
            True, f"Said {near[0]!r}, which sounds like {value!r}."
        )
    return CheckResult(False, f"Wanted {value!r}, the agent said {near[0]!r}.")


def _soundex(word: str) -> str:
    """How a name sounds, coarsely: two spellings with the same code sound
    alike when said."""
    word = _letters(word)
    if not word:
        return ""
    # The first letter is kept by its sound too, so "C" and "K" match.
    last = _SOUNDEX_CODES.get(word[0], "")
    code = last or word[0].upper()
    for letter in word[1:]:
        digit = _SOUNDEX_CODES.get(letter, "")
        if digit and digit != last:
            code += digit
        if letter not in "hw":
            last = digit
    return (code + "000")[:4]
