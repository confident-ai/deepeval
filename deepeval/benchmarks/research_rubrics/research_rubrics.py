import asyncio
import re
from typing import TYPE_CHECKING, Dict, List, Optional, Union

from tqdm import tqdm

from deepeval.benchmarks.base_benchmark import (
    DeepEvalBaseBenchmark,
    DeepEvalBaseBenchmarkResult,
)
from deepeval.benchmarks.research_rubrics.schema import RubricVerdict
from deepeval.benchmarks.research_rubrics.scoring import (
    CriterionResult,
    Grading,
    VERDICT_SCORES,
    breakdown,
    mean_compliance,
    normalise_verdict,
    per_prompt_scores,
)
from deepeval.benchmarks.research_rubrics.template import (
    ResearchRubricsTemplate,
)
from deepeval.benchmarks.utils import unwrap_model_response
from deepeval.dataset import Golden
from deepeval.metrics.utils import initialize_model, trimAndLoadJson
from deepeval.models import DeepEvalBaseLLM
from deepeval.telemetry import capture_benchmark_run
from deepeval.utils import get_or_create_event_loop

if TYPE_CHECKING:
    import pandas as pd

HF_DATASET = "ScaleAI/researchrubrics"

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class ResearchRubrics(DeepEvalBaseBenchmark):
    """ResearchRubrics: rubric-based evaluation of deep research agents.

    Sharma et al., ICLR 2026 (arXiv 2511.07685). 101 research prompts, each
    with expert-written criteria weighted from -5 to +5. A judge model checks
    every criterion against the agent's report; the score is weighted
    compliance (see ``scoring.py``).

    Args:
        grading: "ternary" (0 / 0.5 / 1, the paper's headline setting) or
            "binary" (0 / 1, what the reference code implements).
        judge: the model that grades each criterion. Any DeepEvalBaseLLM or
            model name. ``model`` is accepted as an alias, matching other
            judge-graded benchmarks such as EquityMedQA.
        n_problems: only use the first N prompts, to control cost.
        domains: only use prompts from these domains.
        unscored_as_zero: how to treat criteria the judge failed on or answered
            unreadably. True follows the reference code (scored 0, weight kept);
            False leaves them out. Either way they are counted in
            ``unscored_criteria``.
        max_concurrent: how many judge calls to run at once. A full run is
            about 2,600 calls, so values above 1 save a lot of time with API
            judges. Uses the judge's ``a_generate``.
    """

    def __init__(
        self,
        grading: Grading = "ternary",
        judge: Optional[Union[str, DeepEvalBaseLLM]] = None,
        n_problems: Optional[int] = None,
        domains: Optional[List[str]] = None,
        unscored_as_zero: bool = True,
        max_concurrent: int = 1,
        model: Optional[Union[str, DeepEvalBaseLLM]] = None,
        **kwargs,
    ):
        if judge is not None and model is not None:
            raise ValueError("Pass the judge as `judge` or `model`, not both.")
        if grading not in VERDICT_SCORES:
            raise ValueError(
                f"grading must be 'binary' or 'ternary', got {grading!r}"
            )
        for name, value in (
            ("n_problems", n_problems),
            ("max_concurrent", max_concurrent),
        ):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer")
        super().__init__(**kwargs)
        self.grading: Grading = grading
        self.n_problems = n_problems
        self.domains = domains
        self.unscored_as_zero = unscored_as_zero
        self.max_concurrent = max_concurrent
        self.evaluation_model, self.using_native_evaluation_model = (
            initialize_model(judge if judge is not None else model)
        )

        self.criterion_results: List[CriterionResult] = []
        self.reports: Dict[str, str] = {}
        self.failed_reports: Dict[str, str] = {}
        self.overall_score: Optional[float] = None
        self.prompt_scores: Dict[str, Optional[float]] = {}
        self.domain_scores: Dict[str, Optional[float]] = {}
        self.axis_scores: Dict[str, Optional[float]] = {}
        self.mandatory_scores: Dict[str, Optional[float]] = {}
        self.unscored_criteria: int = 0
        self.predictions: Optional["pd.DataFrame"] = None
        self.task_scores: Optional["pd.DataFrame"] = None
        self.criterion_scores: Optional["pd.DataFrame"] = None

    ###########################################################
    # Running
    ###########################################################

    def evaluate(
        self, model: DeepEvalBaseLLM, *args, **kwargs
    ) -> DeepEvalBaseBenchmarkResult:
        """Generate a report for every prompt with ``model``, then score it.

        If the agent fails on a prompt, the error is kept in
        ``failed_reports`` and the remaining prompts still run.
        """
        goldens = self.load_benchmark_dataset()
        with capture_benchmark_run("ResearchRubrics", len(goldens)):
            reports = {}
            self.failed_reports = {}
            for golden in tqdm(goldens, desc="Generating reports"):
                sample_id = golden.additional_metadata["sample_id"]
                try:
                    report = unwrap_model_response(model.generate(golden.input))
                except Exception as e:
                    self.failed_reports[sample_id] = f"{type(e).__name__}: {e}"
                    continue
                reports[sample_id] = report
            if not reports:
                first_id, first_error = next(
                    iter(self.failed_reports.items()), ("-", "no prompts ran")
                )
                raise RuntimeError(
                    "The model failed on every prompt; see `failed_reports`. "
                    f"First failure ({first_id}): {first_error}"
                )
            scored = [
                g
                for g in goldens
                if g.additional_metadata["sample_id"] in reports
            ]
            return self._score(scored, reports)

    def score_reports(
        self, reports: Dict[str, str]
    ) -> DeepEvalBaseBenchmarkResult:
        """Score reports you already have, keyed by ``sample_id``.

        Useful when your research agent isn't a simple ``generate()`` call.
        Prompts without a report are skipped.
        """
        goldens = [
            g
            for g in self.load_benchmark_dataset()
            if g.additional_metadata["sample_id"] in reports
        ]
        if not goldens:
            raise ValueError(
                "None of the given sample_ids are in the selected prompts."
            )
        self.failed_reports = {}
        with capture_benchmark_run("ResearchRubrics", len(goldens)):
            return self._score(goldens, reports)

    def _score(
        self, goldens: List[Golden], reports: Dict[str, str]
    ) -> DeepEvalBaseBenchmarkResult:
        self.reports = {
            g.additional_metadata["sample_id"]: reports[
                g.additional_metadata["sample_id"]
            ]
            for g in goldens
        }
        jobs = [
            (
                self.reports[g.additional_metadata["sample_id"]],
                rubric,
                g.additional_metadata["sample_id"],
                g.additional_metadata.get("domain"),
            )
            for g in goldens
            for rubric in g.additional_metadata["rubrics"]
        ]
        if self.max_concurrent > 1:
            loop = get_or_create_event_loop()
            self.criterion_results = loop.run_until_complete(
                self._a_judge_all(jobs)
            )
        else:
            self.criterion_results = [
                self._judge(*job) for job in tqdm(jobs, desc="Judging criteria")
            ]
        self._summarise(goldens)
        if self.overall_score is None:
            raise RuntimeError(
                "No criterion could be scored, so there is no overall score. "
                f"{self.unscored_criteria} of {len(self.criterion_results)} "
                "criteria failed or were unreadable; see `criterion_scores`."
            )
        return DeepEvalBaseBenchmarkResult(overall_accuracy=self.overall_score)

    async def _a_judge_all(self, jobs) -> List[CriterionResult]:
        semaphore = asyncio.Semaphore(self.max_concurrent)
        progress = tqdm(total=len(jobs), desc="Judging criteria")

        async def run(job):
            async with semaphore:
                result = await self._a_judge(*job)
            progress.update(1)
            return result

        try:
            return list(await asyncio.gather(*(run(job) for job in jobs)))
        finally:
            progress.close()

    def _new_result(self, rubric, sample_id, domain) -> CriterionResult:
        return CriterionResult(
            sample_id=sample_id,
            criterion=rubric["criterion"],
            weight=float(rubric["weight"]),
            axis=rubric.get("axis"),
            domain=domain,
        )

    def _prompt(self, report: str, rubric: Dict) -> str:
        return ResearchRubricsTemplate.judge_criterion(
            report=report,
            criterion=rubric["criterion"],
            axis=rubric.get("axis") or "",
            weight=rubric["weight"],
            grading=self.grading,
        )

    def _record(self, result: CriterionResult, response) -> CriterionResult:
        try:
            answer = self._parse(response)
        except Exception as e:
            # Keep the reply, so a failed call can be inspected without re-running it.
            result.error = f"{type(e).__name__}: {e}"
            raw = unwrap_model_response(response)
            result.raw_output = (
                raw.model_dump_json()
                if hasattr(raw, "model_dump_json")
                else str(raw)
            )
            return result
        result.raw_verdict = answer.verdict
        result.reason = answer.reason
        result.verdict = normalise_verdict(answer.verdict, self.grading)
        return result

    def _judge(self, report, rubric, sample_id, domain) -> CriterionResult:
        result = self._new_result(rubric, sample_id, domain)
        try:
            response = self.evaluation_model.generate_with_schema(
                self._prompt(report, rubric), schema=RubricVerdict
            )
        except Exception as e:  # recorded, never silently scored
            result.error = f"{type(e).__name__}: {e}"
            return result
        return self._record(result, response)

    async def _a_judge(
        self, report, rubric, sample_id, domain
    ) -> CriterionResult:
        result = self._new_result(rubric, sample_id, domain)
        try:
            response = await self.evaluation_model.a_generate_with_schema(
                self._prompt(report, rubric), schema=RubricVerdict
            )
        except Exception as e:
            result.error = f"{type(e).__name__}: {e}"
            return result
        return self._record(result, response)

    @staticmethod
    def _parse(response) -> RubricVerdict:
        response = unwrap_model_response(response)
        if isinstance(response, RubricVerdict):
            return response
        if isinstance(response, dict):
            return RubricVerdict(**response)
        # Free text: drop a reasoning model's <think> block, then pull out the JSON.
        text = _THINK_BLOCK.sub("", str(response))
        return RubricVerdict(**trimAndLoadJson(text))

    def _summarise(self, goldens: List[Golden]) -> None:
        import pandas as pd

        results = self.criterion_results
        kwargs = dict(
            grading=self.grading, unscored_as_zero=self.unscored_as_zero
        )
        self.unscored_criteria = sum(r.unscored for r in results)
        self.prompt_scores = per_prompt_scores(results, **kwargs)
        self.overall_score = mean_compliance(results, **kwargs)
        self.domain_scores = breakdown(
            results, lambda r: r.domain or "Unknown", **kwargs
        )
        self.axis_scores = breakdown(
            results, lambda r: r.axis or "Unknown", **kwargs
        )
        self.mandatory_scores = breakdown(
            results,
            lambda r: "mandatory" if r.is_mandatory else "optional",
            **kwargs,
        )

        unscored_per_prompt: Dict[str, int] = {}
        for r in results:
            unscored_per_prompt[r.sample_id] = (
                unscored_per_prompt.get(r.sample_id, 0) + r.unscored
            )
        self.predictions = pd.DataFrame(
            [
                {
                    "Sample ID": g.additional_metadata["sample_id"],
                    "Domain": g.additional_metadata.get("domain"),
                    "Input": g.input,
                    "Report": self.reports[g.additional_metadata["sample_id"]],
                    "Score": self.prompt_scores.get(
                        g.additional_metadata["sample_id"]
                    ),
                    "Unscored Criteria": unscored_per_prompt.get(
                        g.additional_metadata["sample_id"], 0
                    ),
                }
                for g in goldens
            ]
        )
        self.task_scores = pd.DataFrame(
            [
                {"Task": domain, "Score": score}
                for domain, score in self.domain_scores.items()
            ]
        )
        self.criterion_scores = pd.DataFrame(
            [
                {
                    "Sample ID": r.sample_id,
                    "Axis": r.axis,
                    "Mandatory": r.is_mandatory,
                    "Criterion": r.criterion,
                    "Weight": r.weight,
                    "Verdict": r.verdict,
                    "Raw Verdict": r.raw_verdict,
                    "Credit": r.score(self.grading),
                    "Reason": r.reason,
                    "Error": r.error,
                    "Raw Output": r.raw_output,
                }
                for r in results
            ]
        )

        print(f"Overall ResearchRubrics compliance: {self.overall_score}")
        if self.unscored_criteria:
            print(
                f"{self.unscored_criteria} of {len(results)} criteria were not "
                "scored (judge error or unreadable verdict); see "
                "`criterion_scores`."
            )
        if self.failed_reports:
            print(
                f"The model failed on {len(self.failed_reports)} prompt(s); "
                "see `failed_reports`."
            )

    ###########################################################
    # Data
    ###########################################################

    def load_benchmark_dataset(self, *args, **kwargs) -> List[Golden]:
        rows = self.dataset
        if rows is None:
            from datasets import load_dataset

            rows = load_dataset(HF_DATASET, split="train")
            self.dataset = rows
        rows = list(rows)
        if self.domains is not None:
            available = {r.get("domain") for r in rows}
            unknown = set(self.domains) - available
            if unknown:
                raise ValueError(
                    f"Unknown domain(s) {sorted(unknown)}. "
                    f"Available: {sorted(d for d in available if d)}"
                )
            rows = [r for r in rows if r.get("domain") in set(self.domains)]
        if self.n_problems is not None:
            rows = rows[: self.n_problems]
        if not rows:
            raise ValueError(
                "No prompts selected: check `domains` and the dataset."
            )

        goldens = []
        for row in rows:
            rubrics = list(row["rubrics"])
            for rubric in rubrics:
                if not rubric.get("criterion") or not isinstance(
                    rubric.get("weight"), (int, float)
                ):
                    raise ValueError(
                        f"Malformed rubric in sample {row.get('sample_id')!r}: "
                        "each criterion needs text and a numeric weight."
                    )
            goldens.append(
                Golden(
                    input=row["prompt"],
                    additional_metadata={
                        "sample_id": row["sample_id"],
                        "domain": row.get("domain"),
                        "conceptual_breadth": row.get("conceptual_breadth"),
                        "logical_nesting": row.get("logical_nesting"),
                        "exploration": row.get("exploration"),
                        "rubrics": rubrics,
                    },
                )
            )
        return goldens
