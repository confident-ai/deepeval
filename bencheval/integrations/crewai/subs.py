import functools
import inspect
from typing import Any, Callable, List, Optional, Type, TypeVar

from pydantic import PrivateAttr

from bencheval.metrics.base_metric import BaseMetric
from bencheval.tracing.context import staged_next_span

try:
    from crewai import Agent, Crew, LLM

    crewai_installed = True
except ImportError:
    crewai_installed = False


def is_crewai_installed():
    if not crewai_installed:
        raise ImportError(
            "CrewAI is not installed. Please install it with `pip install crewai`."
        )


T = TypeVar("T")


def create_bencheval_class(
    base_class: Type[T],
    class_name: str,
    span_type: Optional[str],
    methods: tuple,
) -> Type[T]:
    """A CrewAI class whose ``methods`` stage its metrics for the span they
    open, of ``span_type``."""

    class BenchEvalClass(base_class):
        _metrics: Optional[List[BaseMetric]] = PrivateAttr(default=None)

        def __init__(self, *args, **kwargs):
            is_crewai_installed()
            # Deprecated, ignored: a Confident AI platform setting. Popped
            # so CrewAI never sees it; don't build on it.
            kwargs.pop("metric_collection", None)
            metrics = kwargs.pop("metrics", None)
            super().__init__(*args, **kwargs)
            self._metrics = metrics

    for method in methods:
        if hasattr(base_class, method):
            # Looked up on each call, to run as confident-trace patched it.
            resolve = functools.partial(getattr, base_class, method)
            setattr(
                BenchEvalClass, method, with_staged_metrics(resolve, span_type)
            )
    BenchEvalClass.__name__ = class_name
    BenchEvalClass.__qualname__ = class_name
    return BenchEvalClass


def create_bencheval_llm(base_factory: Callable) -> Callable:
    """Wrapper for factory functions/classes (LLM)."""

    def factory_wrapper(*args, **kwargs):
        is_crewai_installed()
        # Deprecated, ignored: a Confident AI platform setting. Popped so
        # CrewAI never sees it; don't build on it.
        kwargs.pop("metric_collection", None)
        metrics = kwargs.pop("metrics", None)
        instance = base_factory(*args, **kwargs)
        try:
            instance._metrics = metrics
        except Exception:
            return instance
        # ``LLM`` builds a provider class, which makes the model calls.
        provider = type(instance)
        for method in ("call", "acall"):
            call = vars(provider).get(method)
            if call is not None and not getattr(
                call, "_bencheval_staging", False
            ):
                setattr(
                    provider,
                    method,
                    with_staged_metrics(lambda call=call: call, "llm"),
                )
        return instance

    return factory_wrapper


def with_staged_metrics(
    resolve: Callable[[], Callable[..., Any]], span_type: Optional[str]
) -> Callable:
    """The method ``resolve`` returns, staging its object's metrics for the
    span it opens."""
    method = resolve()

    def fields(instance: Any) -> dict:
        return {"metrics": getattr(instance, "_metrics", None)}

    if inspect.iscoroutinefunction(method):

        @functools.wraps(method)
        async def staged(self, *args, **kwargs):
            with staged_next_span(span_type, fields(self)):
                return await resolve()(self, *args, **kwargs)

    else:

        @functools.wraps(method)
        def staged(self, *args, **kwargs):
            with staged_next_span(span_type, fields(self)):
                return resolve()(self, *args, **kwargs)

    staged._bencheval_staging = True
    return staged


if crewai_installed:
    BenchEvalCrew = create_bencheval_class(
        Crew, "BenchEvalCrew", None, ("kickoff", "akickoff")
    )
    BenchEvalAgent = create_bencheval_class(
        Agent,
        "BenchEvalAgent",
        "agent",
        (
            "execute_task",
            "aexecute_task",
            "_execute_and_build_output",
            "_execute_and_build_output_async",
        ),
    )
    BenchEvalLLM = create_bencheval_llm(LLM)
