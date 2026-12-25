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


def _match_jointly(weights: List[Dict[int, float]]) -> Dict[int, int]:
    """Match tools to calls one to one for the highest total weight.

    `weights[tool][call]` is the weight of a pair. Returns `{call: tool}`.
    """
    # A private call of weight 0 stands for leaving that tool unmatched.
    weights = [{**w, -1 - tool: 0.0} for tool, w in enumerate(weights)]
    tool_of: Dict[int, int] = {}
    for new_tool in range(len(weights)):
        # Follow the best chain of moves that frees a call for the new tool.
        # The 1e-6 margin keeps float error from looping.
        gains = {new_tool: 0.0}
        came_from = {}
        end, end_gain = None, float("-inf")
        queue = [new_tool]
        for tool in queue:
            for call, weight in weights[tool].items():
                gain = gains[tool] + weight
                other = tool_of.get(call)
                if other is None:
                    if gain > end_gain:
                        end, end_gain = (tool, call), gain
                elif other != tool:
                    gain -= weights[other][call]
                    if gain > gains.get(other, float("-inf")) + 1e-6:
                        gains[other] = gain
                        came_from[other] = (tool, call)
                        queue.append(other)
        tool, call = end
        while tool in came_from:
            tool_of[call] = tool
            tool, call = came_from[tool]
        tool_of[call] = tool
    return tool_of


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
                called = self._tools_left_for_any_turn(turns, pinned, scorer)
                # Exact and ordered checks go by position, so there the first
                # best call stays the one a pinned tool consumes.
                if pinned and not (
                    self.should_exact_match or self.should_consider_ordering
                ):
                    called = max(
                        called,
                        self._tools_left_by_joint_matching(
                            turns, pinned, unpinned, scorer
                        ),
                        key=lambda left: scorer.score(left, unpinned)[0],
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
        scorer: _ToolCallScorer,
    ) -> List[ToolCall]:
        left = []
        for index, turn in enumerate(turns):
            if turn.role != "assistant":
                continue
            calls = list(turn.tools_called or [])
            for expected in pinned.get(index, []):
                # Detach the call this pinned tool consumed *by position*.
                # `ToolCall.__eq__` compares name, input parameters and output
                # only, so it ignores `type` (and `turn`): `calls.remove(best)`
                # would drop the first call that compares equal instead of the
                # one that actually matched. With a FUNCTION call and an MCP
                # call of the same name and payload, that left the pinned MCP
                # call in the pool and failed an unpinned FUNCTION expectation
                # that the FUNCTION call met.
                best_index: Optional[int] = None
                best_score = 0.0
                for position, call in enumerate(calls):
                    score = scorer._match_score(expected, call)
                    if score > best_score:
                        best_score = score
                        best_index = position
                if best_index is not None:
                    del calls[best_index]
            left.extend(calls)
        return left

    @staticmethod
    def _tools_left_by_joint_matching(
        turns: List[Turn],
        pinned: Dict[int, List[ToolCall]],
        unpinned: List[ToolCall],
        scorer: _ToolCallScorer,
    ) -> List[ToolCall]:
        # Match pinned and unpinned tools to the calls together, so that a
        # pinned tool leaves the call an unpinned one needs. The factor puts
        # pinned tools first: they never settle for less to help an unpinned
        # one.
        calls = [
            (index, call)
            for index, turn in enumerate(turns)
            if turn.role == "assistant"
            for call in turn.tools_called or []
        ]
        pins = [(i, tool) for i, tools in pinned.items() for tool in tools]
        weights = []
        for turn_index, expected in pins + [(None, t) for t in unpinned]:
            factor = 1 if turn_index is None else 1e6
            scores = {
                position: factor * scorer._match_score(expected, call)
                for position, (index, call) in enumerate(calls)
                if turn_index in (None, index)
            }
            weights.append({p: s for p, s in scores.items() if s > 0})
        tool_of = _match_jointly(weights)

        # `scorer` is greedy: in the order of the expected tools, each takes
        # its best call, the last one on a tie. List the matched calls last
        # and in reverse, so that it finds a full match.
        rank = [tool_of.get(p, len(weights)) for p in range(len(calls))]
        left = [p for p in range(len(calls)) if rank[p] >= len(pins)]
        left.sort(key=lambda p: -rank[p])
        return [calls[p][1] for p in left]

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
