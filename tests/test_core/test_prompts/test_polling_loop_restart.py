import asyncio
import importlib
import threading

import pytest

prompt_module = importlib.import_module("deepeval.prompt.prompt")


@pytest.mark.parametrize("previous_state", ["stopped", "closed", "initial"])
def test_polling_loop_is_running_before_it_is_returned(
    monkeypatch, previous_state
):
    previous = None if previous_state == "initial" else asyncio.new_event_loop()
    if previous_state == "closed":
        previous.close()
    monkeypatch.setattr(prompt_module, "_polling_loop", previous)
    monkeypatch.setattr(prompt_module, "_polling_thread", None)
    new_event_loop = asyncio.new_event_loop
    caller = threading.current_thread()
    release_start = threading.Event()
    started = threading.Event()
    created = []

    def delayed_worker_initialization():
        if previous is not None and threading.current_thread() is not caller:
            assert release_start.wait(2)
        loop = new_event_loop()
        created.append(loop)
        loop.call_soon(started.set)
        return loop

    monkeypatch.setattr(
        prompt_module.asyncio, "new_event_loop", delayed_worker_initialization
    )
    try:
        loop = prompt_module._get_or_create_polling_loop()
        assert loop is not previous
        assert loop.is_running()
        assert not loop.is_closed()
        assert prompt_module._get_or_create_polling_loop() is loop

        async def result():
            return "ready"

        assert (
            asyncio.run_coroutine_threadsafe(result(), loop).result(timeout=2)
            == "ready"
        )
    finally:
        release_start.set()
        assert started.wait(2)
        for loop in created:
            loop.call_soon_threadsafe(loop.stop)
        worker = prompt_module._polling_thread
        if worker is not None:
            worker.join(timeout=2)
            assert not worker.is_alive()
        for loop in created:
            loop.close()
        if previous is not None and not previous.is_closed():
            previous.close()
