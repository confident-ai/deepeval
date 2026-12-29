"""The list of skipped tests that the pytest plugin prints after a session."""

import pytest

pytest_plugins = ["pytester"]


def test_skipped_tests_are_listed_with_their_reason(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
):
    pytester.makepyfile(
        test_skips="""
        import pytest

        @pytest.mark.skip(reason="needs the [openai] extra")
        def test_marked():
            pass

        def test_inline():
            pytest.skip("no model configured")

        @pytest.mark.parametrize("golden", ["refund"], ids=["golden0"])
        def test_golden(golden):
            pytest.skip("no API key")

        @pytest.mark.parametrize("prompt", ["[/INST]"])
        def test_prompt(prompt):
            pytest.skip("no model")

        def test_passes():
            pass
        """
    )
    # Rich wraps its output at the terminal width, 80 columns in a pipe
    # unless COLUMNS says otherwise.
    monkeypatch.setenv("COLUMNS", "200")

    # In a subprocess, with the plugin loaded as `deepeval test run` loads
    # it: an in-process session would share the plugin module's state with
    # the session running this test.
    result = pytester.runpytest_subprocess("-p", "deepeval")

    assert [line for line in result.outlines if " was skipped. " in line] == [
        "Test test_skips.py::test_marked was skipped. "
        "Reason: needs the [openai] extra",
        "Test test_skips.py::test_inline was skipped. "
        "Reason: no model configured",
        "Test test_skips.py::test_golden[golden0] was skipped. "
        "Reason: no API key",
        "Test test_skips.py::test_prompt[[/INST]] was skipped. "
        "Reason: no model",
    ]
    assert result.ret == pytest.ExitCode.OK
    result.assert_outcomes(passed=1, skipped=4)
