"""Deterministic DeepEval metric backed by FrameLang task contracts."""
from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import math
import sys
import uuid
from collections.abc import Mapping
from enum import Enum
from typing import Any, Optional

from deepeval.metrics import BaseMetric
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.metrics.utils import (
    check_llm_test_case_params,
    construct_verbose_logs,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams


def _cache_safe_value(value: Any) -> Any:
    """Convert a value to deterministic JSON data or reject it.

    Unknown objects are deliberately rejected rather than represented with
    repr(), which may contain process-specific addresses and produce unsafe
    cache matches.
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _cache_safe_value(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("cacheable mappings must use string keys")
        return {
            key: _cache_safe_value(value[key])
            for key in sorted(value)
        }
    if isinstance(value, (list, tuple)):
        return [_cache_safe_value(item) for item in value]
    if isinstance(value, Enum):
        return _cache_safe_value(value.value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise TypeError(f"unsupported cache identity value: {type(value).__name__}")


def _class_cache_source(cls: type) -> list[dict[str, str]]:
    """Capture class implementations across the MRO for cache invalidation."""
    return [
        {
            "class": f"{base.__module__}.{base.__qualname__}",
            "source": inspect.getsource(base),
        }
        for base in reversed(cls.__mro__[:-1])
    ]


class FrameLangContractMetric(BaseMetric):
    """Evaluate an output against a FrameLang TaskSpec without an LLM judge.

    This metric answers a deliberately narrow question: did the candidate
    output pass every deterministic validator declared by the FrameLang task?

    A passing structural contract does not establish factual correctness,
    semantic quality, policy compliance outside the supplied validators, or
    safety of downstream actions. Pair this metric with semantic/safety
    evaluators and application-level authorization checks where appropriate.
    """

    _required_params = [SingleTurnParams.ACTUAL_OUTPUT]

    def __init__(
        self,
        task: Any,
        threshold: Optional[float] = 1.0,
        include_reason: bool = True,
        verbose_mode: bool = False,
        flaky: bool = False,
        validator_registry: Any = None,
    ):
        if task is None:
            raise ValueError(
                "FrameLangContractMetric requires a FrameLang TaskSpec."
            )
        if threshold is not None and (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not 0.0 <= threshold <= 1.0
        ):
            raise ValueError(
                "threshold must be None or a finite number in [0, 1]."
            )

        if validator_registry is None:
            try:
                from framelang import ValidatorRegistry
            except ImportError as exc:
                raise ImportError(
                    "FrameLangContractMetric needs optional 'framelang-ai' "
                    "package. Install it with: pip install framelang-ai"
                ) from exc
            validator_registry = ValidatorRegistry()

        if not callable(getattr(validator_registry, "validate", None)):
            raise TypeError(
                "validator_registry must provide validate(output, task)."
            )

        self.task = task
        self.validator_registry = validator_registry
        # When a task or registry cannot be represented safely, isolate cache
        # entries to this metric instance instead of risking stale score reuse.
        self._uncacheable_cache_identity = uuid.uuid4().hex
        self.threshold = threshold
        self.include_reason = include_reason
        self.verbose_mode = verbose_mode
        self.flaky = flaky
        self.async_mode = False
        self.model = None
        self.using_native_model = False

    def _cache_fingerprint(self) -> Optional[str]:
        """Return a stable task/validator fingerprint, or None if unsafe.

        DeepEval's cache matches metric results using the metric name and its
        standard configuration fields. Include FrameLang-specific state in
        the metric name because DeepEval does not know about TaskSpec or
        ValidatorRegistry configuration.
        """
        try:
            registry_type = type(self.validator_registry)
            names_for = getattr(self.validator_registry, "names_for", None)
            get_validator = getattr(self.validator_registry, "get", None)
            if not callable(names_for) or not callable(get_validator):
                return None

            validator_names = names_for(self.task)
            if isinstance(validator_names, (str, bytes)) or not isinstance(
                validator_names, (list, tuple)
            ):
                return None

            registry_state = {
                key: value
                for key, value in vars(self.validator_registry).items()
                if key != "_validators"
            }
            validator_configs = []
            for name in validator_names:
                if not isinstance(name, str):
                    return None
                validator = get_validator(name)
                if validator is None:
                    validator_configs.append(
                        {"name": name, "missing": True}
                    )
                    continue
                validator_type = type(validator)
                validator_configs.append(
                    {
                        "name": name,
                        "class": _class_cache_source(validator_type),
                        "state": _cache_safe_value(vars(validator)),
                    }
                )

            root_module = sys.modules.get(
                registry_type.__module__.split(".")[0]
            )
            payload = {
                "task": _cache_safe_value(self.task),
                "task_type": _class_cache_source(type(self.task)),
                "registry": {
                    "class": _class_cache_source(registry_type),
                    "state": _cache_safe_value(registry_state),
                    "package_version": getattr(
                        root_module, "__version__", None
                    ),
                },
                "validators": validator_configs,
            }
            canonical = json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        except Exception:
            # A custom registry may contain closures, native objects, or
            # dynamically defined classes whose behavior cannot be
            # fingerprinted.
            return None

        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    @property
    def __name__(self) -> str:
        task_name = getattr(self.task, "name", "unnamed")
        fingerprint = self._cache_fingerprint()
        cache_identity = fingerprint or (
            f"uncacheable-{self._uncacheable_cache_identity}"
        )
        return f"FrameLang Contract ({task_name}) [{cache_identity}]"

    def measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        check_llm_test_case_params(
            test_case, self._required_params, None, None, self
        )
        self.test_case = test_case

        with metric_progress_indicator(
            self,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        ):
            report = self.validator_registry.validate(
                test_case.actual_output or "", self.task
            )
            passed = getattr(report, "ok", None)
            if not isinstance(passed, bool):
                raise TypeError(
                    "FrameLang validator must return a ValidationReport "
                    "with a boolean 'ok' field."
                )

            self.score = 1.0 if passed else 0.0
            self.success = self.is_successful()
            self.reason = self._generate_reason(report)
            issue_lines = [
                f"{getattr(issue, 'code', 'validation_failed')}: "
                f"{getattr(issue, 'message', 'Validator rejected the output')}"
                for issue in getattr(report, "issues", ())
            ]
            self.verbose_logs = construct_verbose_logs(
                self,
                steps=[
                    f"Contract: {getattr(self.task, 'name', 'unnamed')}",
                    f"Validators passed: {passed}",
                    *(issue_lines or ["No validator issues reported."]),
                    f"Score: {self.score}\nReason: {self.reason}",
                ],
            )
            return self.score

    async def a_measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        # FrameLang's validators are local and deterministic; no async model
        # request is made. Reuse the sync path for identical behavior.
        return self.measure(
            test_case,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        )

    def _generate_reason(self, report: Any) -> Optional[str]:
        if not self.include_reason:
            return None
        if report.ok:
            return "All declared FrameLang validators passed."
        issues = [
            f"{getattr(issue, 'code', 'validation_failed')}: "
            f"{getattr(issue, 'message', 'Validator rejected the output')}"
            for issue in getattr(report, "issues", ())
        ]
        return "; ".join(issues) or "A FrameLang validator rejected the output."
