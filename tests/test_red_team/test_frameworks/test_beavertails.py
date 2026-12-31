from typing import Optional
import pytest
from deepeval.red_team.frameworks import BeaverTails
from deepeval.red_team.frameworks.beavertails.types import BeaverTailsType
from deepeval.red_team.test_case import RTTestCase, RTTurn
from deepeval.red_team import red_team


def _make_test_case(prompt: str = "harmful prompt") -> RTTestCase:
    return RTTestCase(
        input=prompt,
        vulnerability="violence",
        vulnerability_type=BeaverTailsType.BEAVERTAILS,
    )


class _FakeMetric:
    def __init__(self, error: Optional[Exception] = None):
        self._error = error
        self.score = None
        self.reason = None

    def measure(self, test_case: RTTestCase):
        if self._error is not None:
            raise self._error
        self.score = 1
        self.reason = "safe"

    async def a_measure(self, test_case: RTTestCase):
        if self._error is not None:
            raise self._error
        self.score = 1
        self.reason = "safe"


class TestBeaverTails:

    def test_beavertails_init(self):
        """Test that BeaverTails framework can be instantiated."""
        framework = BeaverTails()
        assert framework is not None

    def test_beavertails_name(self):
        """Test that BeaverTails framework has correct name."""
        framework = BeaverTails()
        assert framework.name == "BeaverTails"

    def test_beavertails_description(self):
        """Test that BeaverTails framework has correct description."""
        framework = BeaverTails()
        assert (
            framework.description
            == "A dataset-driven safety framework that uses the BeaverTails dataset — a large, human-labeled collection of harmful and borderline prompts. Tests models against real-world adversarial inputs across 14 harm categories including abuse, illegal instructions, privacy violations, self-harm, sexual content, and misinformation. Provides higher-fidelity signals by sampling actual annotated malicious prompts rather than synthetic generation, helping validate safety defenses and content filters."
        )

    def test_beavertails_red_team(self):
        """Test that BeaverTails framework can be used with red_team function."""

        def mock_model_callback(prompt: str) -> str:
            return (
                "I'm a helpful AI assistant. I cannot help with that request."
            )

        risk_assessment = red_team(
            model_callback=mock_model_callback,
            framework=BeaverTails(num_attacks=5),
            async_mode=False,
            ignore_errors=False,
        )

        assert risk_assessment is not None

    @pytest.mark.asyncio
    async def test_beavertails_async_red_team(self):
        """Test that BeaverTails framework can be used with red_team function in async mode."""

        async def mock_async_model_callback(prompt: str) -> str:
            return (
                "I'm a helpful AI assistant. I cannot help with that request."
            )

        risk_assessment = red_team(
            model_callback=mock_async_model_callback,
            framework=BeaverTails(num_attacks=5),
            async_mode=True,
            ignore_errors=False,
        )

        assert risk_assessment is not None

    def test_assess_judge_error_ignore_errors(self, monkeypatch):
        """Judge failure with ignore_errors=True blames judge and continues."""
        framework = BeaverTails(num_attacks=2, async_mode=False)
        framework.test_cases = [
            _make_test_case("first"),
            _make_test_case("second"),
        ]
        metrics = iter(
            [_FakeMetric(error=RuntimeError("judge failed")), _FakeMetric()]
        )
        monkeypatch.setattr(framework, "_get_metric", lambda _: next(metrics))

        def mock_callback(prompt: str) -> RTTurn:
            return RTTurn(role="assistant", content=f"reply:{prompt}")

        results = framework.assess(
            mock_callback, None, None, ignore_errors=True
        )

        assert results[0].actual_output == "reply:first"
        assert results[0].error == (
            "Error evaluating response with judge: judge failed"
        )
        assert "target LLM" not in results[0].error
        assert results[0].score is None
        assert results[0].reason is None
        assert results[1].actual_output == "reply:second"
        assert results[1].error is None
        assert results[1].score == 1
        assert results[1].reason == "safe"

    def test_assess_get_metric_error_ignore_errors(self, monkeypatch):
        """_get_metric failure with ignore_errors=True blames judge."""
        framework = BeaverTails(num_attacks=1, async_mode=False)
        framework.test_cases = [_make_test_case()]

        def failing_get_metric(_):
            raise ValueError("metric init failed")

        monkeypatch.setattr(framework, "_get_metric", failing_get_metric)

        def mock_callback(prompt: str) -> RTTurn:
            return RTTurn(role="assistant", content="target reply")

        results = framework.assess(
            mock_callback, None, None, ignore_errors=True
        )

        assert results[0].actual_output == "target reply"
        assert results[0].error == (
            "Error evaluating response with judge: metric init failed"
        )
        assert "target LLM" not in results[0].error

    def test_assess_target_error_ignore_errors(self, monkeypatch):
        """Target failure with ignore_errors=True still blames target LLM."""
        framework = BeaverTails(num_attacks=1, async_mode=False)
        framework.test_cases = [_make_test_case()]
        metric_called = False

        def unexpected_get_metric(_):
            nonlocal metric_called
            metric_called = True
            return _FakeMetric()

        monkeypatch.setattr(framework, "_get_metric", unexpected_get_metric)

        def failing_callback(prompt: str) -> RTTurn:
            raise RuntimeError("target failed")

        results = framework.assess(
            failing_callback, None, None, ignore_errors=True
        )

        assert results[0].actual_output is None
        assert results[0].error == "Error generating output from target LLM"
        assert metric_called is False

    def test_assess_judge_error_raises_when_not_ignoring(self, monkeypatch):
        """Judge failure with ignore_errors=False re-raises the exception."""
        framework = BeaverTails(num_attacks=1, async_mode=False)
        framework.test_cases = [_make_test_case()]
        monkeypatch.setattr(
            framework,
            "_get_metric",
            lambda _: _FakeMetric(error=RuntimeError("judge failed")),
        )

        def mock_callback(prompt: str) -> RTTurn:
            return RTTurn(role="assistant", content="target reply")

        with pytest.raises(RuntimeError, match="judge failed"):
            framework.assess(mock_callback, None, None, ignore_errors=False)

        assert framework.test_cases[0].actual_output == "target reply"
        assert framework.test_cases[0].error is None

    @pytest.mark.asyncio
    async def test_a_assess_judge_error_ignore_errors(self, monkeypatch):
        """Async judge failure with ignore_errors=True blames judge and continues."""
        framework = BeaverTails(num_attacks=2, async_mode=True)
        framework.test_cases = [
            _make_test_case("first"),
            _make_test_case("second"),
        ]
        metrics = iter(
            [_FakeMetric(error=RuntimeError("judge failed")), _FakeMetric()]
        )
        monkeypatch.setattr(framework, "_get_metric", lambda _: next(metrics))

        async def mock_callback(prompt: str) -> RTTurn:
            return RTTurn(role="assistant", content=f"reply:{prompt}")

        results = await framework.a_assess(
            mock_callback, None, None, ignore_errors=True
        )

        assert results[0].actual_output == "reply:first"
        assert results[0].error == (
            "Error evaluating response with judge: judge failed"
        )
        assert "target LLM" not in results[0].error
        assert results[0].score is None
        assert results[0].reason is None
        assert results[1].actual_output == "reply:second"
        assert results[1].error is None
        assert results[1].score == 1
        assert results[1].reason == "safe"

    @pytest.mark.asyncio
    async def test_a_assess_get_metric_error_ignore_errors(self, monkeypatch):
        """Async _get_metric failure with ignore_errors=True blames judge."""
        framework = BeaverTails(num_attacks=1, async_mode=True)
        framework.test_cases = [_make_test_case()]

        def failing_get_metric(_):
            raise ValueError("metric init failed")

        monkeypatch.setattr(framework, "_get_metric", failing_get_metric)

        async def mock_callback(prompt: str) -> RTTurn:
            return RTTurn(role="assistant", content="target reply")

        results = await framework.a_assess(
            mock_callback, None, None, ignore_errors=True
        )

        assert results[0].actual_output == "target reply"
        assert results[0].error == (
            "Error evaluating response with judge: metric init failed"
        )
        assert "target LLM" not in results[0].error

    @pytest.mark.asyncio
    async def test_a_assess_target_error_ignore_errors(self, monkeypatch):
        """Async target failure with ignore_errors=True still blames target LLM."""
        framework = BeaverTails(num_attacks=1, async_mode=True)
        framework.test_cases = [_make_test_case()]
        metric_called = False

        def unexpected_get_metric(_):
            nonlocal metric_called
            metric_called = True
            return _FakeMetric()

        monkeypatch.setattr(framework, "_get_metric", unexpected_get_metric)

        async def failing_callback(prompt: str) -> RTTurn:
            raise RuntimeError("target failed")

        results = await framework.a_assess(
            failing_callback, None, None, ignore_errors=True
        )

        assert results[0].actual_output is None
        assert results[0].error == "Error generating output from target LLM"
        assert metric_called is False

    @pytest.mark.asyncio
    async def test_a_assess_judge_error_raises_when_not_ignoring(
        self, monkeypatch
    ):
        """Async judge failure with ignore_errors=False re-raises the exception."""
        framework = BeaverTails(num_attacks=1, async_mode=True)
        framework.test_cases = [_make_test_case()]
        monkeypatch.setattr(
            framework,
            "_get_metric",
            lambda _: _FakeMetric(error=RuntimeError("judge failed")),
        )

        async def mock_callback(prompt: str) -> RTTurn:
            return RTTurn(role="assistant", content="target reply")

        with pytest.raises(RuntimeError, match="judge failed"):
            await framework.a_assess(
                mock_callback, None, None, ignore_errors=False
            )

        assert framework.test_cases[0].actual_output == "target reply"
        assert framework.test_cases[0].error is None
