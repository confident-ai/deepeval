import dataclasses
import hashlib
from deepeval.dataset.expectations import expectation_evidence
import logging
import sys
import json
import os
from typing import TYPE_CHECKING, Any, List, Optional, Dict, Union
from enum import Enum
from httpx import URL
from pydantic import BaseModel, Field

from deepeval.utils import make_model_config

from deepeval.test_case import SingleTurnParams, LLMTestCase, ToolCallParams
from deepeval.test_run.api import MetricData, Classification
from deepeval.utils import (
    delete_file_if_exists,
    is_read_only_env,
    serialize,
)
from deepeval.metrics import BaseMetric
from deepeval.constants import HIDDEN_DIR

if TYPE_CHECKING:
    # Imported lazily: `deepeval.classifiers` depends on `deepeval.metrics`,
    # which imports this module, so a runtime import here would be circular.
    from deepeval.classifiers.base_classifier import BaseClassifier

logger = logging.getLogger(__name__)


portalocker = None
if not is_read_only_env():
    try:
        import portalocker
    except Exception as e:
        logger.warning("failed to import portalocker: %s", e)
else:
    logger.warning("READ_ONLY filesystem: skipping disk cache for test runs.")


CACHE_FILE_NAME = f"{HIDDEN_DIR}/.deepeval-cache.json"
TEMP_CACHE_FILE_NAME = f"{HIDDEN_DIR}/.temp-deepeval-cache.json"
_UNCACHEABLE_DAG_JUDGE_KEY = "uncacheable-custom-judge"


class MetricConfiguration(BaseModel):
    model_config = make_model_config(arbitrary_types_allowed=True)

    ##### Required fields #####
    threshold: Optional[float] = None
    evaluation_model: Optional[str] = None
    strict_mode: bool = False
    criteria: Optional[str] = None
    include_reason: Optional[bool] = None
    n: Optional[int] = None

    ##### Optional fields #####
    evaluation_steps: Optional[List[str]] = None
    assessment_questions: Optional[List[str]] = None
    rubric: Optional[List[Dict[str, Any]]] = None
    dag_judge_key: Optional[str] = None
    expected_schema: Optional[Dict[str, Any]] = None
    embeddings: Optional[str] = None
    evaluation_params: Optional[
        Union[List[SingleTurnParams], List[ToolCallParams]]
    ] = None


class CachedMetricData(BaseModel):
    metric_data: MetricData
    metric_configuration: MetricConfiguration


def _config_dict(config: Any) -> Optional[Dict[str, Any]]:
    return None if config is None else dataclasses.asdict(config)


class CachedLabel(BaseModel):
    name: str
    description: Optional[str] = None


class ClassifierConfiguration(BaseModel):
    labels: List[CachedLabel]
    evaluation_model: Optional[str] = None
    include_reason: bool = True
    allow_none: bool = False
    options: Optional[Dict[str, Any]] = None


class CachedClassification(BaseModel):
    classification: Classification
    classifications: List[Classification] = Field(default_factory=list)
    classifier_configuration: ClassifierConfiguration


class CachedTestCase(BaseModel):
    cached_metrics_data: List[CachedMetricData] = Field(
        default_factory=lambda: []
    )
    cached_classifications: List[CachedClassification] = Field(
        default_factory=lambda: []
    )
    hyperparameters: Optional[str] = Field(None)


class CustomEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, Enum):
            return obj.value
        elif isinstance(obj, BaseModel):
            return obj.model_dump(by_alias=True, exclude_none=True)
        return json.JSONEncoder.default(self, obj)


class CachedTestRun(BaseModel):
    test_cases_lookup_map: Optional[Dict[str, CachedTestCase]] = Field(
        default_factory=lambda: {}
    )

    # saves to file (this happens at the very end of a test run)
    def save(self, f):
        try:
            body = self.model_dump(by_alias=True, exclude_none=True)
        except AttributeError:
            # Pydantic version below 2.0
            body = self.dict(by_alias=True, exclude_none=True)
        json.dump(body, f, cls=CustomEncoder)
        f.flush()
        os.fsync(f.fileno())
        return self

    # load from file (this happens initially during a test run)
    @classmethod
    def load(cls, data):
        return cls(**data)

    def get_cached_api_test_case(self, key: str) -> CachedTestCase:
        return self.test_cases_lookup_map.get(key, None)


class TestRunCacheManager:
    def __init__(self):
        self.disable_write_cache: Optional[bool] = None
        self.cached_test_run: Optional[CachedTestRun] = None
        self.cache_file_name: str = CACHE_FILE_NAME
        self.temp_cached_test_run: Optional[CachedTestRun] = None
        self.temp_cache_file_name: str = TEMP_CACHE_FILE_NAME

    def get_cached_test_case(
        self, test_case: LLMTestCase, hyperparameters: Union[Dict, None]
    ) -> Union[CachedTestCase, None]:
        if self.disable_write_cache or portalocker is None:
            return None

        cached_test_run = self.get_cached_test_run()
        cache_dict = {
            SingleTurnParams.INPUT.value: test_case.input,
            SingleTurnParams.ACTUAL_OUTPUT.value: test_case.actual_output,
            SingleTurnParams.EXPECTED_OUTPUT.value: test_case.expected_output,
            SingleTurnParams.CONTEXT.value: test_case.context,
            SingleTurnParams.RETRIEVAL_CONTEXT.value: (
                [
                    rc.context if hasattr(rc, "context") else rc
                    for rc in test_case.retrieval_context
                ]
                if test_case.retrieval_context
                else None
            ),
            "hyperparameters": hyperparameters,
        }
        if test_case.expectations:
            cache_dict["expectations"] = test_case.expectations.model_dump(
                mode="json"
            )
            cache_dict["expectation_evidence"] = expectation_evidence(test_case)
        test_case_cache_key = serialize(cache_dict)
        cached_test_case = cached_test_run.get_cached_api_test_case(
            test_case_cache_key
        )
        return cached_test_case

    def cache_test_case(
        self,
        test_case: LLMTestCase,
        new_cache_test_case: CachedTestCase,
        hyperparameters: Union[Dict, None],
        to_temp: bool = False,
    ):
        if self.disable_write_cache or portalocker is None:
            return
        cache_dict = {
            SingleTurnParams.INPUT.value: test_case.input,
            SingleTurnParams.ACTUAL_OUTPUT.value: test_case.actual_output,
            SingleTurnParams.EXPECTED_OUTPUT.value: test_case.expected_output,
            SingleTurnParams.CONTEXT.value: test_case.context,
            SingleTurnParams.RETRIEVAL_CONTEXT.value: (
                [
                    rc.context if hasattr(rc, "context") else rc
                    for rc in test_case.retrieval_context
                ]
                if test_case.retrieval_context
                else None
            ),
            "hyperparameters": hyperparameters,
        }
        if test_case.expectations:
            cache_dict["expectations"] = test_case.expectations.model_dump(
                mode="json"
            )
            cache_dict["expectation_evidence"] = expectation_evidence(test_case)
        test_case_cache_key = serialize(cache_dict)
        cached_test_run = self.get_cached_test_run(from_temp=to_temp)
        cached_test_run.test_cases_lookup_map[test_case_cache_key] = (
            new_cache_test_case
        )
        self.save_cached_test_run(to_temp=to_temp)

    def set_cached_test_run(
        self, cached_test_run: CachedTestRun, temp: bool = False
    ):
        if self.disable_write_cache or portalocker is None:
            return

        if temp:
            self.temp_cached_test_run = cached_test_run
        else:
            self.cached_test_run = cached_test_run

    def save_cached_test_run(self, to_temp: bool = False):
        if self.disable_write_cache or portalocker is None:
            return

        if to_temp:
            try:
                with portalocker.Lock(
                    self.temp_cache_file_name, mode="w"
                ) as file:
                    self.temp_cached_test_run = self.temp_cached_test_run.save(
                        file
                    )
            except Exception as e:
                print(
                    f"In save_cached_test_run, temp={to_temp}, Error saving test run to disk {e}",
                    file=sys.stderr,
                )
        else:
            try:
                with portalocker.Lock(self.cache_file_name, mode="w") as file:
                    self.cached_test_run = self.cached_test_run.save(file)
            except Exception as e:
                print(
                    f"In save_cached_test_run, temp={to_temp}, Error saving test run to disk {e}",
                    file=sys.stderr,
                )

    def create_cached_test_run(self, temp: bool = False):
        if self.disable_write_cache or portalocker is None:
            return

        cached_test_run = CachedTestRun()
        self.set_cached_test_run(cached_test_run, temp)
        self.save_cached_test_run(to_temp=temp)

    def get_cached_test_run(
        self, from_temp: bool = False
    ) -> Union[CachedTestRun, None]:
        if self.disable_write_cache or portalocker is None:
            return

        should_create_cached_test_run = False
        if from_temp:
            if self.temp_cached_test_run:
                return self.temp_cached_test_run

            if not os.path.exists(self.temp_cache_file_name):
                self.create_cached_test_run(temp=from_temp)

            try:
                with portalocker.Lock(
                    self.temp_cache_file_name,
                    mode="r",
                    flags=portalocker.LOCK_SH | portalocker.LOCK_NB,
                ) as file:
                    content = file.read().strip()
                    try:
                        data = json.loads(content)
                        self.temp_cached_test_run = CachedTestRun.load(data)
                    except Exception:
                        should_create_cached_test_run = True
            except portalocker.exceptions.LockException as e:
                print(
                    f"In get_cached_test_run, temp={from_temp}, Lock acquisition failed: {e}",
                    file=sys.stderr,
                )

            if should_create_cached_test_run:
                self.create_cached_test_run(temp=from_temp)

            return self.temp_cached_test_run
        else:
            if self.cached_test_run:
                return self.cached_test_run

            if not os.path.exists(self.cache_file_name):
                self.create_cached_test_run()

            try:
                with portalocker.Lock(
                    self.cache_file_name,
                    mode="r",
                    flags=portalocker.LOCK_SH | portalocker.LOCK_NB,
                ) as file:
                    content = file.read().strip()
                    try:
                        data = json.loads(content)
                        self.cached_test_run = CachedTestRun.load(data)
                    except Exception:
                        should_create_cached_test_run = True

            except portalocker.exceptions.LockException as e:
                print(
                    f"In get_cached_test_run, temp={from_temp}, Lock acquisition failed: {e}",
                    file=sys.stderr,
                )

            if should_create_cached_test_run:
                self.create_cached_test_run(temp=from_temp)

            return self.cached_test_run

    def wrap_up_cached_test_run(self):
        if portalocker is None:
            return

        if self.disable_write_cache:
            # Clear cache if write cache is disabled
            delete_file_if_exists(self.cache_file_name)
            delete_file_if_exists(self.temp_cache_file_name)
            return

        self.get_cached_test_run(from_temp=True)
        try:
            with portalocker.Lock(self.cache_file_name, mode="w") as file:
                self.temp_cached_test_run = self.temp_cached_test_run.save(file)
        except Exception as e:
            print(
                f"In wrap_up_cached_test_run, Error saving test run to disk, {e}",
                file=sys.stderr,
            )
        finally:
            delete_file_if_exists(self.temp_cache_file_name)


global_test_run_cache_manager = TestRunCacheManager()

############ Helper Functions #############


class Cache:
    @staticmethod
    def get_metric_data(
        metric: BaseMetric, cached_test_case: Optional[CachedTestCase]
    ) -> Optional[CachedMetricData]:
        if not cached_test_case:
            return None
        for cached_metric_data in cached_test_case.cached_metrics_data:
            if (
                cached_metric_data.metric_data.name == metric.__name__
                and Cache.same_metric_configs(
                    metric,
                    cached_metric_data.metric_configuration,
                )
            ):
                return cached_metric_data
        return None

    @staticmethod
    def same_metric_configs(
        metric: BaseMetric,
        metric_configuration: MetricConfiguration,
    ) -> bool:
        dag_judge_key = Cache._dag_judge_key(metric)
        if (
            dag_judge_key == _UNCACHEABLE_DAG_JUDGE_KEY
            or dag_judge_key != metric_configuration.dag_judge_key
        ):
            return False
        config_fields = [
            "threshold",
            "evaluation_model",
            "strict_mode",
            "include_reason",
            "n",
            "language",
            "embeddings",
            "evaluation_params",
            "assessment_questions",
            "evaluation_steps",
            "rubric",
            "expected_schema",
        ]

        for field in config_fields:
            metric_value = getattr(metric, field, None)
            cached_value = getattr(metric_configuration, field, None)
            if field == "rubric":
                metric_value = Cache._serialize_rubric(metric_value)
            if field == "expected_schema":
                metric_value = Cache._serialize_expected_schema(metric_value)

            # TODO: Refactor. This won't work well with custom metrics
            if field == "evaluation_steps":
                if metric_value is not None:
                    if metric_value == cached_value:
                        continue
                else:
                    try:
                        # For GEval only
                        if metric.criteria is not None:
                            criteria_value = getattr(metric, "criteria", None)
                            cached_criteria_value = getattr(
                                metric_configuration, "criteria", None
                            )
                            if criteria_value != cached_criteria_value:
                                return False
                            continue
                    except Exception:
                        # For non-GEval
                        continue

            if field == "embeddings" and metric_value is not None:
                metric_value = metric_value.__class__.__name__

            if metric_value != cached_value:
                return False

        return True

    @staticmethod
    def get_classification(
        classifier: "BaseClassifier",
        cached_test_case: Optional[CachedTestCase],
    ) -> Optional[CachedClassification]:
        """Return the cached classification for this classifier, if the cached
        run used the same name, label set (names and descriptions) and judge
        model, and did not error. ``expected_label`` / ``success`` on the
        cached row are stale by design and must be recomputed by the caller."""
        if not cached_test_case:
            return None
        if classifier.label_discovery_config is not None:
            return None
        configuration = Cache.create_classifier_configuration(classifier)
        for cached in cached_test_case.cached_classifications:
            if (
                cached.classification.name == classifier.__name__
                and cached.classification.error is None
                and cached.classifier_configuration == configuration
            ):
                return cached
        return None

    @staticmethod
    def create_classifier_configuration(
        classifier: "BaseClassifier",
    ) -> ClassifierConfiguration:
        return ClassifierConfiguration(
            labels=[
                CachedLabel(name=label.name, description=label.description)
                for label in classifier.labels
            ],
            evaluation_model=classifier.evaluation_model,
            include_reason=classifier.include_reason,
            allow_none=getattr(classifier, "allow_none", False),
            options=Cache._classifier_options(classifier),
        )

    @staticmethod
    def _classifier_options(
        classifier: "BaseClassifier",
    ) -> Optional[Dict[str, Any]]:
        from deepeval.classifiers.classifier.steps.truncate import (
            MAX_CONTENT_CHARS,
        )

        template_name = getattr(
            getattr(classifier, "classification_template", None),
            "__name__",
            None,
        )
        options = {
            "multi_label": classifier.multi_label or None,
            "max_content_chars": (
                None
                if classifier.max_content_chars == MAX_CONTENT_CHARS
                else classifier.max_content_chars
            ),
            "evidence_config": _config_dict(classifier.evidence_config),
            "review_config": _config_dict(classifier.review_config),
            "description": classifier.description,
            "template": (
                None if template_name == "ClassifierTemplate" else template_name
            ),
            "agent_profile": _config_dict(classifier.agent_profile),
        }
        options = {
            key: value for key, value in options.items() if value is not None
        }
        return options or None

    @staticmethod
    def _serialize_rubric(rubric: Any) -> Optional[List[Dict[str, Any]]]:
        # GEval's rubric changes the score the judge gives, so a cached score
        # is only reused for the same rubric. Stored as JSON-ready dicts so a
        # rubric read back from the cache file compares equal.
        if not rubric:
            return None
        return [item.model_dump(mode="json") for item in rubric]

    @staticmethod
    def _dag_judge_key(metric: BaseMetric) -> Optional[str]:
        from deepeval.metrics import DAGMetric, GEval
        from deepeval.metrics.dag import VerdictNode
        from deepeval.models import llms

        if not isinstance(metric, DAGMetric):
            return None

        positions = {node: i for i, node in enumerate(metric.dag.indegree)}
        judges = {}
        for node, position in positions.items():
            if not isinstance(node, VerdictNode):
                continue
            child = node.child
            if (
                isinstance(child, GEval)
                and child._judge_model_args["model"] is not None
            ):
                model = child.model
                model_type = type(model)
                # Custom judges can hide their backend behind the same class and
                # model name, including subclasses of built-in wrappers.
                if vars(llms).get(model_type.__name__) is not model_type:
                    return _UNCACHEABLE_DAG_JUDGE_KEY

                # Built-in judges can serve the same model name from
                # different endpoints or deployments. Keep credentials out.
                route = {}
                for field in (
                    "base_url",
                    "deployment_name",
                    "api_version",
                    "provider",
                    "region",
                    "project",
                    "location",
                    "use_vertexai",
                ):
                    value = getattr(model, field, None)
                    if isinstance(value, (str, bool)):
                        route[field] = value
                # Some providers resolve the endpoint on the SDK client.
                client_url = getattr(
                    getattr(model, "model", None), "base_url", None
                )
                if isinstance(client_url, (str, URL)):
                    route["base_url"] = str(client_url)
                judges[position] = (
                    "model",
                    model_type.__module__,
                    model_type.__qualname__,
                    model.get_model_name(),
                    route,
                )
            elif isinstance(child, DAGMetric):
                nested_key = Cache._dag_judge_key(child)
                if nested_key == _UNCACHEABLE_DAG_JUDGE_KEY:
                    return nested_key
                if nested_key is not None:
                    judges[position] = ("dag", nested_key)
        if not judges:
            return None

        # Traverse the same graph used by the runner. The verdict and its
        # incoming edges identify the branch even when registration order changes.
        routes = [
            (
                type(node).__name__,
                getattr(node, "verdict", None),
                getattr(node, "criteria", None),
                getattr(node, "instructions", None),
                getattr(node, "output_label", None),
                getattr(node, "evaluation_params", None),
                getattr(node, "score", None),
                [
                    positions[parent]
                    for parent in metric.dag.parents.get(node, ())
                ],
            )
            for node in positions
        ]
        payload = json.dumps(
            [routes, judges], cls=CustomEncoder, separators=(",", ":")
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    @staticmethod
    def _serialize_expected_schema(schema: Any) -> Optional[Dict[str, Any]]:
        # JsonCorrectnessMetric passes or fails an output against this schema,
        # so a cached result is only reused for the same one.
        if schema is None:
            return None
        try:
            return schema.model_json_schema()
        except Exception:
            # Types JSON Schema can't express: key on the model's name.
            return {"title": getattr(schema, "__qualname__", repr(schema))}

    @staticmethod
    def create_metric_configuration(metric: BaseMetric) -> MetricConfiguration:
        config_kwargs = {}
        config_fields = [
            "threshold",
            "evaluation_model",
            "strict_mode",
            "include_reason",  # checked
            "n",  # checked
            "criteria",  # checked
            "language",  # can't check
            "embeddings",  #
            "strict_mode",  # checked
            "evaluation_steps",  # checked
            "evaluation_params",  # checked
            "assessment_questions",  # checked
            "rubric",  # checked
            "expected_schema",  # checked
        ]
        for field in config_fields:
            value = getattr(metric, field, None)
            if field == "embeddings" and value is not None:
                value = value.__class__.__name__
            if field == "rubric":
                value = Cache._serialize_rubric(value)
            if field == "expected_schema":
                value = Cache._serialize_expected_schema(value)
            config_kwargs[field] = value

        return MetricConfiguration(
            dag_judge_key=Cache._dag_judge_key(metric), **config_kwargs
        )
