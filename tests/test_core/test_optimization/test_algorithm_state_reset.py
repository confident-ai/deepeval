from __future__ import annotations

import random
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from deepeval.dataset.golden import Golden
from deepeval.optimizer.algorithms import COPRO, MIPROV2, SIMBA
from deepeval.optimizer.algorithms.miprov2 import miprov2 as miprov2_module
from deepeval.optimizer.algorithms.miprov2.bootstrapper import DemonstrationSet
from deepeval.optimizer.types import SimbaTraceRecord
from deepeval.prompt.prompt import Prompt


def _goldens(n: int = 2) -> list[Golden]:
    return [Golden(input=f"q{i}", expected_output=f"a{i}") for i in range(n)]


def test_copro_execute_resets_archive_between_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    goldens = _goldens(2)
    runner = COPRO(depth=1, breadth=1, minibatch_size=1, random_state=0)
    runner.optimizer_model = MagicMock()

    proposer = MagicMock()
    proposer.propose_bootstrap.side_effect = [
        [Prompt(text_template="run1 child")],
        [Prompt(text_template="run2 child")],
    ]
    proposer.propose_from_history.return_value = []
    monkeypatch.setattr(
        COPRO,
        "_init_components",
        lambda self: setattr(self, "proposer", proposer),
    )

    def _fake_eval(self, cfg, mb):
        text = cfg.prompts[COPRO.SINGLE_MODULE_ID].text_template or ""
        return (0.9, "fb") if "child" in text else (0.5, "fb")

    monkeypatch.setattr(COPRO, "_evaluate_candidate", _fake_eval)

    scorer = MagicMock()
    scorer.score_pareto.side_effect = [
        [1.0, 1.0],  # run 1 best candidate
        [0.2, 0.2],  # run 2 best candidate
    ]
    runner.scorer = scorer

    best1, report1 = runner.execute(Prompt(text_template="run1 root"), goldens)
    best2, report2 = runner.execute(Prompt(text_template="run2 root"), goldens)

    assert best1.text_template == "run1 child"
    assert best2.text_template == "run2 child"
    assert scorer.score_pareto.call_count == 2
    assert report1.pareto_scores[report1.best_id] == [1.0, 1.0]
    assert report2.pareto_scores[report2.best_id] == [0.2, 0.2]
    assert set(report1.pareto_scores).isdisjoint(set(report2.pareto_scores))
    assert set(report1.parents).isdisjoint(set(report2.parents))
    assert set(report1.prompt_configurations).isdisjoint(
        set(report2.prompt_configurations)
    )


@pytest.mark.asyncio
async def test_copro_a_execute_resets_archive_between_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    goldens = _goldens(2)
    runner = COPRO(depth=1, breadth=1, minibatch_size=1, random_state=0)
    runner.optimizer_model = MagicMock()

    proposer = MagicMock()
    proposer.a_propose_bootstrap = AsyncMock(
        side_effect=[
            [Prompt(text_template="run1 async child")],
            [Prompt(text_template="run2 async child")],
        ]
    )
    proposer.a_propose_from_history = AsyncMock(return_value=[])
    monkeypatch.setattr(
        COPRO,
        "_init_components",
        lambda self: setattr(self, "proposer", proposer),
    )

    async def _fake_a_eval(self, cfg, mb):
        text = cfg.prompts[COPRO.SINGLE_MODULE_ID].text_template or ""
        return (0.9, "fb") if "child" in text else (0.5, "fb")

    monkeypatch.setattr(COPRO, "_a_evaluate_candidate", _fake_a_eval)

    scorer = MagicMock()
    scorer.a_score_pareto = AsyncMock(
        side_effect=[
            [1.0, 1.0],
            [0.2, 0.2],
        ]
    )
    runner.scorer = scorer

    best1, report1 = await runner.a_execute(
        Prompt(text_template="run1 root"), goldens
    )
    best2, report2 = await runner.a_execute(
        Prompt(text_template="run2 root"), goldens
    )

    assert best1.text_template == "run1 async child"
    assert best2.text_template == "run2 async child"
    assert scorer.a_score_pareto.await_count == 2
    assert report1.pareto_scores[report1.best_id] == [1.0, 1.0]
    assert report2.pareto_scores[report2.best_id] == [0.2, 0.2]
    assert set(report1.pareto_scores).isdisjoint(set(report2.pareto_scores))
    assert set(report1.prompt_configurations).isdisjoint(
        set(report2.prompt_configurations)
    )


def test_simba_execute_resets_archive_between_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    goldens = _goldens(2)
    runner = SIMBA(
        iterations=1,
        minibatch_size=1,
        num_candidates=1,
        num_samples=2,
        minibatch_full_eval_steps=1,
        random_state=0,
    )
    runner.optimizer_model = MagicMock()

    real_rng = random.Random(42)
    mock_rng = MagicMock()
    mock_rng.sample.side_effect = lambda g, k: real_rng.sample(g, k)
    mock_rng.choice.return_value = "rule"
    runner.random_state = mock_rng

    proposer = MagicMock()
    proposer.rewrite_from_introspection.side_effect = [
        Prompt(text_template="run1 simba child"),
        Prompt(text_template="run2 simba child"),
    ]
    monkeypatch.setattr(
        SIMBA,
        "_init_components",
        lambda self: setattr(self, "proposer", proposer),
    )

    scorer = MagicMock()
    scorer.score_minibatch.return_value = 0.9
    scorer.score_pareto.side_effect = [
        [1.0, 1.0],  # run 1 full eval
        [0.2, 0.2],  # run 2 full eval (lower than run 1)
    ]
    runner.scorer = scorer

    trace_calls = [0]

    def _fake_trace(self, cfg, golden) -> SimbaTraceRecord:
        trace_calls[0] += 1
        score = 1.0 if trace_calls[0] % 2 == 1 else 0.1
        return SimbaTraceRecord(
            output=f"o{trace_calls[0]}", score=score, feedback="f"
        )

    monkeypatch.setattr(SIMBA, "_execute_trace", _fake_trace)

    best1, report1 = runner.execute(Prompt(text_template="run1 root"), goldens)
    best2, report2 = runner.execute(Prompt(text_template="run2 root"), goldens)

    assert best1.text_template == "run1 simba child"
    assert best2.text_template == "run2 simba child"
    assert scorer.score_pareto.call_count == 2
    assert report1.pareto_scores[report1.best_id] == [1.0, 1.0]
    assert report2.pareto_scores[report2.best_id] == [0.2, 0.2]
    assert set(report1.pareto_scores).isdisjoint(set(report2.pareto_scores))
    assert set(report1.parents).isdisjoint(set(report2.parents))
    assert set(report1.prompt_configurations).isdisjoint(
        set(report2.prompt_configurations)
    )


@pytest.mark.asyncio
async def test_simba_a_execute_resets_archive_between_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    goldens = _goldens(2)
    runner = SIMBA(
        iterations=1,
        minibatch_size=1,
        num_candidates=1,
        num_samples=2,
        minibatch_full_eval_steps=1,
        random_state=0,
    )
    runner.optimizer_model = MagicMock()

    real_rng = random.Random(42)
    mock_rng = MagicMock()
    mock_rng.sample.side_effect = lambda g, k: real_rng.sample(g, k)
    mock_rng.choice.return_value = "rule"
    runner.random_state = mock_rng

    proposer = MagicMock()
    proposer.a_rewrite_from_introspection = AsyncMock(
        side_effect=[
            Prompt(text_template="run1 async simba child"),
            Prompt(text_template="run2 async simba child"),
        ]
    )
    monkeypatch.setattr(
        SIMBA,
        "_init_components",
        lambda self: setattr(self, "proposer", proposer),
    )

    scorer = MagicMock()
    scorer.a_score_minibatch = AsyncMock(return_value=0.9)
    scorer.a_score_pareto = AsyncMock(
        side_effect=[
            [1.0, 1.0],  # run 1 full eval
            [0.2, 0.2],  # run 2 full eval (lower than run 1)
        ]
    )
    runner.scorer = scorer

    trace_calls = [0]

    async def _fake_a_trace(self, cfg, golden) -> SimbaTraceRecord:
        trace_calls[0] += 1
        score = 1.0 if trace_calls[0] % 2 == 1 else 0.1
        return SimbaTraceRecord(
            output=f"a{trace_calls[0]}", score=score, feedback="f"
        )

    monkeypatch.setattr(SIMBA, "_a_execute_trace", _fake_a_trace)

    best1, report1 = await runner.a_execute(
        Prompt(text_template="run1 root"), goldens
    )
    best2, report2 = await runner.a_execute(
        Prompt(text_template="run2 root"), goldens
    )

    assert best1.text_template == "run1 async simba child"
    assert best2.text_template == "run2 async simba child"
    assert scorer.a_score_pareto.await_count == 2
    assert report1.pareto_scores[report1.best_id] == [1.0, 1.0]
    assert report2.pareto_scores[report2.best_id] == [0.2, 0.2]
    assert set(report1.pareto_scores).isdisjoint(set(report2.pareto_scores))
    assert set(report1.prompt_configurations).isdisjoint(
        set(report2.prompt_configurations)
    )


class _DummyTrial:
    def __init__(self):
        self.params = {}

    def suggest_categorical(self, name, choices):
        choice = choices[0]
        self.params[name] = choice
        return choice


class _DummyStudy:
    def __init__(self):
        self._trial = _DummyTrial()

    def ask(self):
        return self._trial

    def tell(self, trial, score):
        self.best_trial = trial

    @property
    def best_trial(self):
        return self._trial

    @best_trial.setter
    def best_trial(self, trial):
        self._trial = trial


class _DummyProposer:
    def propose(self, prompt, goldens, num_candidates):
        return [prompt]

    async def a_propose(self, prompt, goldens, num_candidates):
        return [prompt]


class _DummyBootstrapper:
    def bootstrap(self, prompt, goldens):
        return [DemonstrationSet(demonstrations=[])]

    async def a_bootstrap(self, prompt, goldens):
        return [DemonstrationSet(demonstrations=[])]


def _setup_miprov2(monkeypatch: pytest.MonkeyPatch) -> MIPROV2:
    monkeypatch.setattr(miprov2_module, "OPTUNA_AVAILABLE", True)
    monkeypatch.setattr(miprov2_module, "TPESampler", lambda seed: None)
    monkeypatch.setattr(
        miprov2_module,
        "optuna",
        SimpleNamespace(
            create_study=lambda **kwargs: _DummyStudy(),
            logging=SimpleNamespace(
                WARNING=0,
                set_verbosity=lambda *args, **kwargs: None,
            ),
        ),
    )
    algo = MIPROV2(
        num_trials=1,
        num_candidates=1,
        minibatch_full_eval_steps=1,
        random_state=0,
    )
    algo.optimizer_model = object()
    algo._init_components = lambda: (
        setattr(algo, "proposer", _DummyProposer()),
        setattr(algo, "bootstrapper", _DummyBootstrapper()),
    )
    return algo


def test_miprov2_execute_resets_archive_between_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    goldens = _goldens(1)
    algo = _setup_miprov2(monkeypatch)
    scorer = MagicMock()
    scorer.score_minibatch.side_effect = [0.95, 0.2]
    scorer.score_pareto.side_effect = [
        [1.0],  # run 1 full eval
        [0.2],  # run 2 full eval (lower than run 1)
    ]
    algo.scorer = scorer

    best1, report1 = algo.execute(Prompt(text_template="run1 prompt"), goldens)
    best2, report2 = algo.execute(Prompt(text_template="run2 prompt"), goldens)

    assert best1.text_template == "run1 prompt"
    assert best2.text_template == "run2 prompt"
    assert scorer.score_pareto.call_count == 2
    assert report1.pareto_scores[report1.best_id] == [1.0]
    assert report2.pareto_scores[report2.best_id] == [0.2]
    assert set(report1.pareto_scores).isdisjoint(set(report2.pareto_scores))
    assert set(report1.parents).isdisjoint(set(report2.parents))
    assert set(report1.prompt_configurations).isdisjoint(
        set(report2.prompt_configurations)
    )


@pytest.mark.asyncio
async def test_miprov2_a_execute_resets_archive_between_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    goldens = _goldens(1)
    algo = _setup_miprov2(monkeypatch)
    scorer = MagicMock()
    scorer.a_score_minibatch = AsyncMock(side_effect=[0.95, 0.2])
    scorer.a_score_pareto = AsyncMock(
        side_effect=[
            [1.0],  # run 1 full eval
            [0.2],  # run 2 full eval (lower than run 1)
        ]
    )
    algo.scorer = scorer

    best1, report1 = await algo.a_execute(
        Prompt(text_template="run1 async prompt"), goldens
    )
    best2, report2 = await algo.a_execute(
        Prompt(text_template="run2 async prompt"), goldens
    )

    assert best1.text_template == "run1 async prompt"
    assert best2.text_template == "run2 async prompt"
    assert scorer.a_score_pareto.await_count == 2
    assert report1.pareto_scores[report1.best_id] == [1.0]
    assert report2.pareto_scores[report2.best_id] == [0.2]
    assert set(report1.pareto_scores).isdisjoint(set(report2.pareto_scores))
    assert set(report1.prompt_configurations).isdisjoint(
        set(report2.prompt_configurations)
    )
