from typing import Dict, List, Optional, Tuple

from deepeval.errors import MissingTestCaseParamsError
from deepeval.metrics import BaseConversationalMetric
from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorSystem,
    EvaluatorTarget,
)
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.metrics.tool_correctness.tool_correctness import (
    ToolCorrectnessMetric,
)
from deepeval.metrics.utils import construct_verbose_logs, prepare_measure
from deepeval.test_case import (
    ConversationalTestCase,
    MultiTurnParams,
    ToolCall,
    ToolCallParams,
    Turn,
)


class _ToolCallScorer(ToolCorrectnessMetric):
    def __init__(
        self,
        evaluation_params: List[ToolCallParams],
        should_exact_match: bool,
        should_consider_ordering: bool,
    ):
        self.evaluation_params = evaluation_params
        self.should_exact_match = should_exact_match
        self.should_consider_ordering = should_consider_ordering
        self.strict_mode = False
        self.threshold = 0

    def score(
        self, tools_called: List[ToolCall], expected_tools: List[ToolCall]
    ) -> Tuple[float, str]:
        self.tools_called = tools_called
        self.expected_tools = expected_tools
        return self._calculate_score(), self._generate_reason()


class ConversationToolCorrectnessMetric(BaseConversationalMetric):
    _required_test_case_params = [
        MultiTurnParams.ROLE,
        MultiTurnParams.CONTENT,
        MultiTurnParams.EXPECTED_TOOLS,
    ]
    evaluator_info = EvaluatorInfo(
        summary="Measures how well the `tools_called` in the assistant `turns` match the test case's `expected_tools`, checking tools pinned to a turn against that turn and the rest against the whole conversation.",
        use_when=[
            "You have a list of the tools an AI agent should call during a conversation, optionally pinned to specific turns.",
            "You want a code-based check that needs no judge model.",
        ],
        avoid_when=[
            "You have no expected tools and want the tool choices and arguments judged against what the user asked; use tool_use.",
            "You are evaluating a single input and output; use tool_correctness.",
        ],
        systems=[EvaluatorSystem.AI_AGENT],
        concern=EvaluatorConcern.TOOL_USE,
        targets=[EvaluatorTarget.MULTI_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC],
        score_meaning="The score is the average over the per-turn and whole-conversation checks. 1 means the tools called matched the expected tools in every check; 0 means none matched.",
    )

    def __init__(
        self,
        threshold: Optional[float] = 0.5,
        evaluation_params: Optional[List[ToolCallParams]] = None,
        should_exact_match: bool = False,
        should_consider_ordering: bool = False,
        include_reason: bool = True,
        async_mode: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        flaky: bool = False,
    ):
        self.threshold = 1 if strict_mode else threshold
        self.evaluation_params = list(evaluation_params or [])
        self.should_exact_match = should_exact_match
        self.should_consider_ordering = should_consider_ordering
        self.include_reason = include_reason
        self.async_mode = async_mode
        self.strict_mode = strict_mode
        self.verbose_mode = verbose_mode
        self.flaky = flaky
        self.model = None
        self.using_native_model = None
        self.evaluation_model = None

    def measure(
        self,
        test_case: ConversationalTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        prepare_measure(self, test_case, multimodal=False)
        turns = test_case.turns
        pinned = self._pinned_tools(turns, test_case.expected_tools)
        unpinned = [t for t in test_case.expected_tools if t.turn is None]

        with metric_progress_indicator(
            self, _show_indicator=_show_indicator, _in_component=_in_component
        ):
            checks = [
                (f"Turn {index}", turns[index].tools_called or [], tools)
                for index, tools in sorted(pinned.items())
            ]
            scorer = _ToolCallScorer(
                self.evaluation_params,
                self.should_exact_match,
                self.should_consider_ordering,
            )
            if unpinned or not pinned:
                label = "Any turn" if pinned else "Conversation"
                called = self._tools_left_for_any_turn(
                    turns, pinned, unpinned, scorer
                )
                checks.append((label, called, unpinned))

            self.check_scores = []
            for label, called, expected in checks:
                score, reason = scorer.score(called, expected)
                self.check_scores.append(
                    {"check": label, "score": score, "reason": reason}
                )
            self.tools_called = self._tools_called(turns)

            score = sum(c["score"] for c in self.check_scores) / len(checks)
            self.score = (
                0 if self.strict_mode and score < self.threshold else score
            )
            self.reason = self._reason() if self.include_reason else None
            self.success = self.is_successful()
            self.verbose_logs = construct_verbose_logs(
                self,
                steps=[
                    *(
                        f"{c['check']}: score {c['score']:.2f}. {c['reason']}"
                        for c in self.check_scores
                    ),
                    f"Score: {self.score}\nReason: {self.reason}",
                ],
            )
            return self.score

    async def a_measure(
        self,
        test_case: ConversationalTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        return self.measure(
            test_case,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        )

    @staticmethod
    def _tools_called(turns: List[Turn]) -> List[ToolCall]:
        return [
            tool
            for turn in turns
            if turn.role == "assistant"
            for tool in (turn.tools_called or [])
        ]

    @staticmethod
    def _tools_left_for_any_turn(
        turns: List[Turn],
        pinned: Dict[int, List[ToolCall]],
        unpinned: List[ToolCall],
        scorer: _ToolCallScorer,
    ) -> List[ToolCall]:
        calls_by_turn = {
            index: list(turn.tools_called or [])
            for index, turn in enumerate(turns)
            if turn.role == "assistant"
        }
        # A hold-back is (turn index, pinned tool, position of its call).

        def pool(held: List[Tuple[int, ToolCall, int]]) -> List[ToolCall]:
            # Detach the calls pinned tools consumed *by position*.
            # `ToolCall.__eq__` compares name, input parameters and output
            # only, so it ignores `type` (and `turn`): `calls.remove(best)`
            # would drop the first call that compares equal instead of the
            # one that actually matched. With a FUNCTION call and an MCP
            # call of the same name and payload, that left the pinned MCP
            # call in the pool and failed an unpinned FUNCTION expectation
            # that the FUNCTION call met.
            held_back = {(index, position) for index, _, position in held}
            return [
                call
                for index, calls in calls_by_turn.items()
                for position, call in enumerate(calls)
                if (index, position) not in held_back
            ]

        def pool_score(held: List[Tuple[int, ToolCall, int]]) -> float:
            return scorer.score(pool(held), unpinned)[0]

        def first_choices(greedy: bool) -> List[Tuple[int, ToolCall, int]]:
            # Each pinned tool holds back a call it matches best: the first
            # one, or (greedy) the one whose removal leaves the best "Any
            # turn" score given the hold-backs chosen so far.
            held = []
            for index, calls in calls_by_turn.items():
                for expected in pinned.get(index, []):
                    taken = {p for i, _, p in held if i == index}
                    scores = {
                        p: scorer._match_score(expected, call)
                        for p, call in enumerate(calls)
                        if p not in taken
                    }
                    best_score = max(scores.values(), default=0.0)
                    if best_score == 0:
                        continue
                    tied = [p for p, s in scores.items() if s == best_score]
                    position = tied[0]
                    if greedy:
                        position = max(
                            tied,
                            key=lambda p: pool_score(
                                held + [(index, expected, p)]
                            ),
                        )
                    held.append((index, expected, position))
            return held

        # Ordered scoring credits calls by position, so there the first call
        # stays.
        if not unpinned or scorer.should_consider_ordering:
            return pool(first_choices(greedy=False))

        # Unordered scoring credits a pinned tool to any call it matches
        # equally well, so a hold-back can move to such a call. Start from
        # the better of the two first choices (the first-position one on a
        # tie), then move one hold-back at a time while that strictly raises
        # the "Any turn" score. One pinned tool's best call can depend on
        # what another pinned tool, in any turn, holds back.
        held = max(first_choices(False), first_choices(True), key=pool_score)
        best_score = pool_score(held)
        improved = True
        while improved:
            improved = False
            for k in range(len(held)):
                index, expected, current = held[k]
                calls = calls_by_turn[index]
                score = scorer._match_score(expected, calls[current])
                taken = {p for i, _, p in held if i == index}
                for position, call in enumerate(calls):
                    if (
                        position in taken
                        or scorer._match_score(expected, call) != score
                    ):
                        continue
                    moved = held[:k] + [(index, expected, position)]
                    moved += held[k + 1 :]
                    moved_score = pool_score(moved)
                    if moved_score > best_score:
                        held, best_score, improved = moved, moved_score, True
                        break
        return pool(held)

    def _pinned_tools(
        self, turns: List[Turn], expected_tools: List[ToolCall]
    ) -> Dict[int, List[ToolCall]]:
        pinned: Dict[int, List[ToolCall]] = {}
        for tool in expected_tools:
            if tool.turn is None:
                continue
            if not 0 <= tool.turn < len(turns):
                self.error = (
                    f"Expected tool '{tool.name}' is pinned to turn "
                    f"{tool.turn}, but the conversation only has "
                    f"{len(turns)} turns."
                )
                raise MissingTestCaseParamsError(self.error)
            if turns[tool.turn].role != "assistant":
                self.error = (
                    f"Expected tool '{tool.name}' is pinned to turn "
                    f"{tool.turn}, which is not an assistant turn."
                )
                raise MissingTestCaseParamsError(self.error)
            pinned.setdefault(tool.turn, []).append(tool)
        return pinned

    def _reason(self) -> str:
        if len(self.check_scores) == 1:
            return self.check_scores[0]["reason"]
        failing = [c for c in self.check_scores if c["score"] < 1]
        passed = len(self.check_scores) - len(failing)
        lines = [
            f"The score is {self.score:.2f}: {passed} of "
            f"{len(self.check_scores)} checks passed."
        ]
        lines += [
            f"- {c['check']} ({c['score']:.2f}): {c['reason']}" for c in failing
        ]
        return "\n".join(lines)

    @property
    def __name__(self):
        return "Conversation Tool Correctness"
