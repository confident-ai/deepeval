"""``observe`` must detect coroutine functions without the deprecated
``asyncio.iscoroutinefunction`` (deprecated in Python 3.14)."""

import inspect
import warnings

from deepeval.tracing import observe


def test_observe_keeps_coroutine_functions_async():
    @observe()
    async def work(x):
        return x

    assert inspect.iscoroutinefunction(work)


def test_observe_keeps_sync_functions_sync():
    @observe()
    def work(x):
        return x

    assert not inspect.iscoroutinefunction(work)
    assert work(3) == 3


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
