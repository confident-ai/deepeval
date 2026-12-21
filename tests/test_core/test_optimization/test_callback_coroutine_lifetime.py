import asyncio
import inspect

import pytest

from deepeval.dataset import Golden
from deepeval.errors import DeepEvalError
from deepeval.optimizer.utils import (
    a_invoke_model_callback,
    invoke_model_callback,
)
from deepeval.prompt import Prompt


async def answer():
    return "answer"


def test_sync_optimizer_closes_the_coroutine_it_rejects():
    pending = answer()
    try:
        with pytest.raises(DeepEvalError, match="returned an awaitable"):
            invoke_model_callback(
                model_callback=lambda prompt, golden: pending,
                prompt=Prompt(text_template="Answer the question"),
                golden=Golden(input="question"),
            )
        assert inspect.getcoroutinestate(pending) == inspect.CORO_CLOSED
    finally:
        pending.close()


@pytest.mark.asyncio
async def test_sync_optimizer_does_not_cancel_a_caller_owned_future():
    pending = asyncio.get_running_loop().create_future()
    with pytest.raises(DeepEvalError, match="returned an awaitable"):
        invoke_model_callback(
            model_callback=lambda prompt, golden: pending,
            prompt=Prompt(text_template="Answer the question"),
            golden=Golden(input="question"),
        )
    assert not pending.done()
    pending.set_result("answer")
    assert await pending == "answer"


@pytest.mark.asyncio
async def test_async_optimizer_awaits_coroutine_normally():
    assert (
        await a_invoke_model_callback(
            model_callback=lambda prompt, golden: answer(),
            prompt=Prompt(text_template="Answer the question"),
            golden=Golden(input="question"),
        )
        == "answer"
    )


def test_sync_optimizer_returns_regular_callback_result():
    assert (
        invoke_model_callback(
            model_callback=lambda prompt, golden: "answer",
            prompt=Prompt(text_template="Answer the question"),
            golden=Golden(input="question"),
        )
        == "answer"
    )
