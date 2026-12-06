import inspect
import warnings

import pytest

from bencheval.tracing import observe

asgiref_sync = pytest.importorskip("asgiref.sync")


def _blocking(x):
    return x * 2


def test_observe_keeps_sync_to_async_callable_async():
    wrapped = observe()(asgiref_sync.sync_to_async(_blocking))

    assert inspect.iscoroutinefunction(wrapped)


def test_observe_keeps_plain_sync_function_sync():
    wrapped = observe()(_blocking)

    assert not inspect.iscoroutinefunction(wrapped)
    assert wrapped(3) == 6


def test_observe_keeps_coroutine_functions_async():
    @observe()
    async def work(x):
        return x

    assert inspect.iscoroutinefunction(work)


def test_observe_emits_no_deprecation_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)

        @observe()
        async def work():
            return None

        @observe()
        def sync_work():
            return None

    assert inspect.iscoroutinefunction(work)
    assert not inspect.iscoroutinefunction(sync_work)
