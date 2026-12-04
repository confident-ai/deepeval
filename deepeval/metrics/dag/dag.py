from typing import Optional, Union
from deepeval.metrics import BaseMetric
from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorTarget,
)
from deepeval.test_case import (
    LLMTestCase,
)
from deepeval.utils import get_or_create_event_loop
from deepeval.metrics.utils import (
    check_llm_test_case_params,
    construct_verbose_logs,
    initialize_model,
    initialize_system_one_model,
)
from deepeval.config.eval_mode import EvalModeName, resolve_eval_mode
from deepeval.models import DeepEvalBaseLLM, DeepEvalBaseSystemOneModel
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.metrics.g_eval.schema import *
from deepeval.metrics.dag.graph import DeepAcyclicGraph
from deepeval.metrics.dag.utils import (
    copy_graph,
    is_valid_dag_from_roots,
    extract_required_params,
)


class DAGMetric(BaseMetric):
    evaluator_info = EvaluatorInfo(
        summary="Measures a test case against a decision tree you build, where task nodes process test case fields, judgement nodes pick a branch, and the verdict reached gives the score you assigned to it.",
        use_when=[
            "Your criteria are conditional rules, such as failing at once when a requirement is missing and judging quality only otherwise.",
            "You want to fix the score for every outcome yourself instead of letting a judge choose a number.",
        ],
        avoid_when=[
            "One holistic judgement stated as plain-language criteria is enough; use g_eval.",
            "You are judging a whole conversation; use conversational_dag.",
        ],
        concern=EvaluatorConcern.GENERAL_PURPOSE,
        targets=[EvaluatorTarget.SINGLE_TURN],
        eval_modes=[
            EvaluatorEvalMode.LLM,
            EvaluatorEvalMode.HYBRID,
        ],
        score_meaning="The score is the one you assigned to the verdict the graph reaches, divided by 10: 1 for a verdict you scored 10, 0 for a verdict you scored 0.",
    )

    def __init__(
        self,
        name: str,
        dag: DeepAcyclicGraph,
        model: Optional[Union[str, DeepEvalBaseLLM]] = None,
        system_one_model: Optional[
            Union[str, DeepEvalBaseSystemOneModel]
        ] = None,
        eval_mode: Optional[EvalModeName] = None,
        threshold: Optional[float] = 0.5,
        include_reason: bool = True,
        async_mode: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        _include_dag_suffix: bool = True,
        flaky: bool = False,
    ):
        if (
            is_valid_dag_from_roots(
                root_nodes=dag.root_nodes, multiturn=dag.multiturn
            )
            == False
        ):
            raise ValueError("Cycle detected in DAG graph.")

        self._verbose_steps: List[str] = []
        self.dag = copy_graph(dag)
        self.name = name
        # A DAG has no whole-chain System One form (the user defines the
        # graph), so under `system_one` its judgement nodes ask Jev with no
        # fallback, and task nodes still need the LLM: it is always built.
        self.eval_mode = resolve_eval_mode(eval_mode)
        self.model, self.using_native_model = initialize_model(model)
        self.system_one_model = initialize_system_one_model(
            system_one_model, self.eval_mode
        )
        self.evaluation_model = self.model.get_model_name()
        self.threshold = 1 if strict_mode else threshold
        self.include_reason = include_reason
        self.strict_mode = strict_mode
        self.async_mode = async_mode
        self.verbose_mode = verbose_mode
        self.flaky = flaky
        self._include_dag_suffix = _include_dag_suffix

    def measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        multimodal = test_case.multimodal
        check_llm_test_case_params(
            test_case,
            extract_required_params(self.dag.root_nodes, self.dag.multiturn),
            None,
            None,
            self,
            self.model,
            multimodal,
        )

        self.evaluation_cost = 0 if self.using_native_model else None
        self.input_tokens = 0 if self.using_native_model else None
        self.output_tokens = 0 if self.using_native_model else None
        self._verbose_steps = []
        with metric_progress_indicator(
            self, _show_indicator=_show_indicator, _in_component=_in_component
        ):
            if self.async_mode:
                loop = get_or_create_event_loop()
                loop.run_until_complete(
                    self.a_measure(
                        test_case,
                        _show_indicator=False,
                        _in_component=_in_component,
                    )
                )
            else:
                self.dag._execute(metric=self, test_case=test_case)
                self.success = self.is_successful()
                self.verbose_logs = construct_verbose_logs(
                    self,
                    steps=[
                        *self._verbose_steps,
                        f"Score: {self.score}\nReason: {self.reason}",
                    ],
                )
            return self.score

    async def a_measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        multimodal = test_case.multimodal
        check_llm_test_case_params(
            test_case,
            extract_required_params(self.dag.root_nodes, self.dag.multiturn),
            None,
            None,
            self,
            self.model,
            multimodal,
        )

        self.evaluation_cost = 0 if self.using_native_model else None
        self.input_tokens = 0 if self.using_native_model else None
        self.output_tokens = 0 if self.using_native_model else None
        self._verbose_steps = []
        with metric_progress_indicator(
            self,
            async_mode=True,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        ):
            await self.dag._a_execute(metric=self, test_case=test_case)
            self.success = self.is_successful()
            self.verbose_logs = construct_verbose_logs(
                self,
                steps=[
                    *self._verbose_steps,
                    f"Score: {self.score}\nReason: {self.reason}",
                ],
            )
            return self.score

    def upload(self):
        from deepeval.utils import make_console
        from deepeval.confident.api import Api, Endpoints, HttpMethods
        from deepeval.metrics.dag.utils import construct_dag_upload_payload

        api = Api()
        payload = construct_dag_upload_payload(
            name=self.name, dag=self.dag, multi_turn=False
        )
        data, _ = api.send_request(
            method=HttpMethods.POST,
            endpoint=Endpoints.METRICS_ENDPOINT,
            body=payload,
        )
        self.metric_id = data.get("id")
        if self.metric_id:
            make_console().print(
                "[rgb(5,245,141)]✓[/rgb(5,245,141)] Metric "
                f"'{self.name}' [DAG] uploaded successfully "
                f"(id: [bold]{self.metric_id}[/bold])"
            )
        return data

    def pull(self):
        from deepeval.utils import make_console
        from deepeval.confident.api import Api, Endpoints, HttpMethods
        from deepeval.metrics.dag.utils import build_dag_from_payload

        api = Api()
        data, _ = api.send_request(
            method=HttpMethods.GET,
            endpoint=Endpoints.METRIC_ENDPOINT,
            url_params={"name": self.name},
        )
        dag_json = data.get("dag")
        if not dag_json:
            raise ValueError(
                f"Metric '{self.name}' has no DAG graph and cannot be pulled "
                "as a DAGMetric."
            )
        self.dag = build_dag_from_payload(dag_json, multiturn=False)
        self.metric_id = data.get("id")
        make_console().print(
            "[rgb(5,245,141)]✓[/rgb(5,245,141)] Metric "
            f"'{self.name}' [DAG] pulled successfully"
        )
        return data

    @property
    def __name__(self):
        if self._include_dag_suffix:
            return f"{self.name} [DAG]"
        else:
            return self.name
