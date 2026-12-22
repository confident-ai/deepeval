"""Agent-as-a-judge that gives a label instead of a score.

You say in plain words what to label and list the labels to choose from; an
AI agent investigates the test case with the same tools as ``AgentJudge`` (it
reads the test case, trace or conversation, and runs deepeval evaluators),
then picks the label whose description matches what it found."""

import asyncio
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Type, Union, cast

from deepeval.classifiers.agent_judge.schema import LabelAction
from deepeval.metrics.agent_judge.schema import AgentAction
from deepeval.classifiers.base_classifier import (
    NONE_LABEL,
    BaseClassifier,
    Label,
)
from deepeval.classifiers.utils import normalize_labels, resolve_label
from deepeval.config.settings import get_settings
from deepeval.metrics.agent_judge.agent_judge import (
    _TARGET_DESCRIPTIONS,
    _VERDICT_TOOL,
    AgentJudge,
    AgentJudgeRun,
    AnyTestCase,
    JudgeTool,
    OnStep,
)
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.metrics.utils import construct_verbose_logs
from deepeval.models import (
    DeepEvalBaseAudioDecisionModel,
    DeepEvalBaseLLM,
    DeepEvalBaseSystemOneModel,
    LLMToolCall,
    LLMToolResponse,
)
from deepeval.semantic_layer.evaluator import EvaluatorTarget
from deepeval.templates import make_template_class
from deepeval.test_run.api import Classification
from deepeval.utils import get_or_create_event_loop, prettify_list

AgentJudgeClassifierTemplate = make_template_class(
    "AgentJudgeClassifier", feature="classifiers"
)


@dataclass
class _LabelRun(AgentJudgeRun):
    label: Optional[str] = None
    # Set when the last step forced a label that is not one of the labels.
    error: Optional[str] = None


class _LabelJudge(AgentJudge):
    """`AgentJudge` whose verdict is a label chosen from its owner's labels.
    Only the verdict and the prompts change; the investigation is the
    judge's own."""

    _action_schema = LabelAction
    _cross_check_gate = " Your label must agree with the checks you recorded."

    def __init__(self, owner: "AgentJudgeClassifier", **kwargs: Any):
        self._owner = owner
        super().__init__(**kwargs)

    def _start_run(self) -> _LabelRun:
        run = _LabelRun()
        self.steps = run.steps
        self._checks = run.checks
        return run

    def _step_prompt(
        self,
        target: EvaluatorTarget,
        tools: List[JudgeTool],
        run: AgentJudgeRun,
        force: bool,
    ) -> str:
        return self._owner._get_prompt(
            "next_action",
            **self._prompt_context(target),
            tools=json.dumps(
                [
                    {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                    for t in tools
                ],
                indent=2,
            ),
            history=(
                json.dumps(run.steps, indent=2, default=str)
                if run.steps
                else "(no steps yet)"
            ),
            force_verdict=force,
            mismatches=", ".join(self._mismatches()) or None,
        )

    def _instructions_message(self, target: EvaluatorTarget) -> Dict[str, Any]:
        return {
            "role": "user",
            "content": self._owner._get_prompt(
                "instructions",
                **self._prompt_context(target),
                max_steps=self.max_steps,
            ),
        }

    def _prompt_context(self, target: EvaluatorTarget) -> Dict[str, Any]:
        return {
            "prompt": self.prompt,
            "labels": self._owner._labels_text(),
            "allow_none": self._owner.allow_none,
            "target_description": _TARGET_DESCRIPTIONS[target],
            "has_query": target is EvaluatorTarget.TRAJECTORY,
        }

    def _verdict_tool_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": _VERDICT_TOOL,
                "description": "Give your label, which ends the evaluation: the label whose description matches the evidence, and a reason that names the evidence it rests on.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "label": {
                            "type": "string",
                            "enum": self._owner._label_choices(),
                        },
                        "reason": {"type": "string"},
                    },
                    "required": ["label", "reason"],
                },
            },
        }

    def _take_native_verdict(
        self,
        run: AgentJudgeRun,
        response: LLMToolResponse,
        call: LLMToolCall,
        force: bool,
    ) -> Optional[Dict[str, str]]:
        try:
            args = json.loads(call.arguments) if call.arguments else {}
            if not isinstance(args, dict):
                raise TypeError("arguments must be a JSON object")
        except (ValueError, TypeError) as e:
            if force:
                raise self._no_verdict_error() from e
            return {"error": f"give_verdict needs a label and a reason: {e!r}"}
        label, reason = args.get("label"), args.get("reason")
        action = LabelAction(
            thought=response.content or "",
            label=None if label is None else str(label),
            reason=None if reason is None else str(reason),
        )
        if self._take_verdict(run, action, force):
            return None
        return self._verdict_error(action)

    def _take_verdict(
        self, run: AgentJudgeRun, action: AgentAction, force: bool
    ) -> bool:
        """Record the label and return True when `action` gives one of the
        labels. On the last step a label that is not one of them is recorded
        as an error, and anything else is an error too."""
        label_run = cast(_LabelRun, run)
        verdict = cast(LabelAction, action)
        if verdict.tool is not None or verdict.label is None:
            if force:
                raise self._no_verdict_error()
            return False
        owner = self._owner
        label = resolve_label(verdict.label, owner.labels, owner.allow_none)
        if label is None:
            if not force:
                return False
            label_run.error = owner._unknown_label_error(verdict.label)
        label_run.label = None if label in (None, NONE_LABEL) else label
        label_run.reason = verdict.reason
        label_run.steps.append(
            {
                "thought": verdict.thought,
                "label": label_run.label,
                "status": "failed" if label_run.error else "done",
            }
        )
        self._notify(label_run)
        return True

    def _verdict_error(self, action: AgentAction) -> Dict[str, str]:
        verdict = cast(LabelAction, action)
        if verdict.label is None:
            return {"error": "Call a tool, or give a label."}
        return {"error": self._owner._unknown_label_error(verdict.label)}

    def _finish(self, tools: List[JudgeTool], run: AgentJudgeRun) -> None:
        self.label = cast(_LabelRun, run).label
        self.reason = run.reason if self.include_reason else None
        self.verbose_logs = self._verbose_logs(tools, run)

    def _verbose_logs(self, tools: List[JudgeTool], run: AgentJudgeRun) -> str:
        steps = []
        for i, step in enumerate(run.steps, start=1):
            if "label" in step:
                steps.append(f"{i}. label {step['label'] or NONE_LABEL}")
            else:
                result = step["result"]
                steps.append(
                    f"{i}. {step['tool']}({json.dumps(step['arguments'], default=str)})"
                    f" -> {result[:200]}{'…' if len(result) > 200 else ''}"
                )
        return construct_verbose_logs(
            self,
            steps=[
                f"Prompt:\n{self.prompt}",
                f"Labels:\n{self._owner._labels_text()}",
                f"Judging: {self.target.value if self.target else None}",
                f"Tool calls: {'native' if run.native else 'JSON'}",
                f"Evaluators available: {len(self.available_evaluators)}",
                "Evaluators unavailable:\n"
                + prettify_list(
                    [
                        f"{k}: {v}"
                        for k, v in self.unavailable_evaluators.items()
                    ]
                ),
                f"Agent Steps:\n{prettify_list(steps)}",
                f"Label: {self.label}\nReason: {self.reason}",
            ],
        )


class AgentJudgeClassifier(BaseClassifier):
    """Labels a test case, trace or conversation by having an AI agent
    investigate it, as ``AgentJudge`` does, then pick one of your labels,
    or none when ``allow_none`` is set.

    ``steps`` holds the agent's steps from the last run; ``on_step`` is
    called with a copy of them whenever one starts or ends."""

    def __init__(
        self,
        name: str,
        prompt: str,
        labels: Sequence[Union[str, Label]],
        model: Optional[Union[str, DeepEvalBaseLLM]] = None,
        decision_model: Optional[Union[str, DeepEvalBaseSystemOneModel]] = None,
        audio_decision_model: Optional[DeepEvalBaseAudioDecisionModel] = None,
        allow_none: bool = False,
        max_steps: int = 20,
        include_reason: bool = True,
        async_mode: bool = True,
        verbose_mode: bool = False,
        on_step: Optional[OnStep] = None,
        use_default_decision_models: bool = True,
        classification_template: Type[
            AgentJudgeClassifierTemplate
        ] = AgentJudgeClassifierTemplate,
    ):
        if not name or not name.strip():
            raise ValueError("AgentJudgeClassifier 'name' cannot be empty.")
        self.name = name
        self.prompt = prompt
        self.labels = normalize_labels(labels)
        self.allow_none = allow_none
        self.max_steps = max_steps
        self.include_reason = include_reason
        self.async_mode = async_mode
        self.verbose_mode = verbose_mode
        self.on_step = on_step
        self.use_default_decision_models = use_default_decision_models
        self.classification_template = classification_template
        # Deepeval's result cache tells classifier configurations apart by
        # their description, so a changed prompt is never served a stale label.
        self.description = prompt
        self.steps: List[Dict[str, Any]] = []
        self.verbose_logs: Optional[str] = None

        self._judge = _LabelJudge(
            self,
            name=name,
            prompt=prompt,
            model=model,
            decision_model=decision_model,
            audio_decision_model=audio_decision_model,
            max_steps=max_steps,
            include_reason=include_reason,
            async_mode=async_mode,
            verbose_mode=verbose_mode,
            on_step=on_step,
            use_default_decision_models=use_default_decision_models,
        )
        self.model = self._judge.model
        self.using_native_model = self._judge.using_native_model
        self.evaluation_model = self._judge.evaluation_model
        self.decision_model = self._judge.decision_model
        self.audio_decision_model = self._judge.audio_decision_model

    def classify(
        self,
        test_case: AnyTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> Optional[str]:
        with metric_progress_indicator(
            self, _show_indicator=_show_indicator, _in_component=_in_component
        ):
            if self.async_mode:
                settings = get_settings()
                get_or_create_event_loop().run_until_complete(
                    asyncio.wait_for(
                        self.a_classify(
                            test_case,
                            _show_indicator=False,
                            _in_component=_in_component,
                        ),
                        timeout=(
                            None
                            if settings.DEEPEVAL_DISABLE_TIMEOUTS
                            else settings.DEEPEVAL_PER_TASK_TIMEOUT_SECONDS
                        ),
                    )
                )
                return self.label
            self._reset()
            judge = self._judge
            target = judge._prepare(test_case)
            tools = judge._build_tools(test_case, target, is_async=False)
            try:
                run = judge._run_agent(test_case, target, tools)
            finally:
                self._take_usage()
            self._take_run(tools, run)
            return self.label

    async def a_classify(
        self,
        test_case: AnyTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> Optional[str]:
        with metric_progress_indicator(
            self,
            async_mode=True,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        ):
            self._reset()
            judge = self._judge
            target = judge._prepare(test_case)
            tools = judge._build_tools(test_case, target, is_async=True)
            try:
                run = await judge._a_run_agent(test_case, target, tools)
            finally:
                self._take_usage()
            self._take_run(tools, run)
            return self.label

    def _reset(self) -> None:
        self.label = None
        self.reason = None
        self.error = None
        self.classifications = []
        self.steps = []
        self.verbose_logs = None

    def _take_usage(self) -> None:
        judge = self._judge
        self.steps = judge.steps
        self.evaluation_cost = judge.evaluation_cost
        self.input_tokens = judge.input_tokens
        self.output_tokens = judge.output_tokens

    def _take_run(self, tools: List[JudgeTool], run: _LabelRun) -> None:
        judge = self._judge
        judge._finish(tools, run)
        self.label = judge.label
        self.reason = judge.reason
        self.error = run.error
        self.verbose_logs = judge.verbose_logs
        if self.label is not None and self.error is None:
            self.classifications = [
                Classification(
                    name=self.name, label=self.label, reason=self.reason
                )
            ]

    def _labels_text(self) -> str:
        return "\n".join(
            (
                f"- {label.name}: {label.description}"
                if label.description
                else f"- {label.name}"
            )
            for label in self.labels
        )

    def _label_choices(self) -> List[str]:
        names = [label.name for label in self.labels]
        return [*names, NONE_LABEL] if self.allow_none else names

    def _unknown_label_error(self, label: str) -> str:
        choices = ", ".join(repr(c) for c in self._label_choices())
        return f"{label!r} is not one of the labels. Give one of: {choices}."
