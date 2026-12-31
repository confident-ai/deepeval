from unittest.mock import Mock

import deepeval.test_run.test_run as tr_mod
from deepeval.test_run.api import LLMApiTestCase


def test_post_test_run_keeps_every_test_case(monkeypatch):
    # The upload sends test cases in batches. The run must still hold every
    # test case afterwards, so that a later JUnit XML export sees them all.
    run = tr_mod.TestRun()
    run.test_cases = [
        LLMApiTestCase(name=f"case-{i}", input="Hi", order=i) for i in range(5)
    ]
    api = Mock()
    api.send_request.return_value = ({"id": "run-id"}, "link")
    monkeypatch.setattr(tr_mod, "Api", Mock(return_value=api))
    monkeypatch.setattr(tr_mod, "get_is_running_deepeval", lambda: False)
    monkeypatch.setenv("CONFIDENT_TEST_CASE_BATCH_SIZE", "2")

    tr_mod.TestRunManager().post_test_run(run)

    assert api.send_request.call_count > 1
    assert [case.name for case in run.test_cases] == [
        f"case-{i}" for i in range(5)
    ]
