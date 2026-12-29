from deepeval.evaluate.expectations import (
    with_expectation_evaluators,
    metrics_for_expectations,
    has_metrics_for_case,
)
import logging

from rich.progress import (
    Progress,
    TextColumn,
    BarColumn,
    TimeElapsedColumn,
    TaskProgressColumn,
)
from typing import (
    Callable,
    List,
    Optional,
    Union,
)
from copy import deepcopy
import asyncio
import time

from deepeval.evaluate.configs import (
    ErrorConfig,
    DisplayConfig,
    CacheConfig,
    AsyncConfig,
)
from deepeval.metrics.utils import copy_metrics
from deepeval.metrics.utils.system_one_batch import (
    measure_system_one_batch,
    a_measure_system_one_batch,
)
from deepeval.utils import (
    get_per_task_timeout_seconds,
    get_gather_timeout,
)
from deepeval.telemetry import record_test_case
from deepeval.metrics import (
    BaseMetric,
    BaseConversationalMetric,
)
from deepeval.metrics.indicator import (
    measure_metrics_with_indicator,
    classify_with_indicator,
    hydrate_classifier_from_cache,
)
from deepeval.classifiers.base_classifier import BaseClassifier
from deepeval.classifiers.utils import copy_classifiers
from deepeval.models.retry_policy import (
    set_outer_deadline,
    reset_outer_deadline,
    run_sync_with_timeout,
)
from deepeval.test_case import (
    LLMTestCase,
    ConversationalTestCase,
)
from deepeval.test_case.api import create_api_test_case
from deepeval.test_run import (
    global_test_run_manager,
    ConversationalApiTestCase,
    TestRunManager,
    TestRun,
    Classification,
)
from deepeval.test_run.cache import (
    global_test_run_cache_manager,
    Cache,
    CachedTestCase,
    CachedMetricData,
    CachedClassification,
)
from deepeval.evaluate.types import TestResult
from deepeval.evaluate.utils import (
    attach_classifications,
    create_metric_data,
    create_classifications,
    create_test_result,
)
from deepeval.utils import add_pbar, update_pbar, custom_console
from deepeval.tracing.types import TestCaseMetricPair
from deepeval.config.settings import get_settings

logger = logging.getLogger(__name__)


from deepeval.evaluate.execute._common import (
    _await_with_outer_deadline,
    _execute_metric,
    _execute_classifier,
    _log_gather_timeout,
    _timeout_msg,
)


def _reset_classifiers(classifiers: List[BaseClassifier]) -> None:
    for classifier in classifiers:
        classifier.error = None
        classifier.label = None
        classifier.reason = None
        classifier.success = None
        classifier.classifications = []


def _collect_classifications(
    classifiers: List[BaseClassifier],
    test_case: Union[LLMTestCase, ConversationalTestCase],
    new_cached_test_case: Optional[CachedTestCase],
) -> List[Classification]:
    """Build the ``Classification``s of every classifier and, when a cache
    bucket is given, record error-free results for reuse."""
    expected_labels = test_case.expected_labels or {}
    classifications: List[Classification] = []
    for classifier in classifiers:
        created = create_classifications(
            classifier, expected_labels.get(classifier.name)
        )
        classifications.extend(created)

        if (
            new_cached_test_case is not None
            and classifier.error is None
            and classifier.label_discovery_config is None
        ):
            cached_classifications = deepcopy(created)
            if cached_classifications[0].evaluation_cost is not None:
                cached_classifications[0].evaluation_cost = 0
            new_cached_test_case.cached_classifications.append(
                CachedClassification(
                    classification=cached_classifications[0],
                    classifications=(
                        cached_classifications
                        if classifier.classifications
                        else []
                    ),
                    classifier_configuration=Cache.create_classifier_configuration(
                        classifier
                    ),
                )
            )
    return classifications


def _mark_unfinished_classifiers(
    classifiers: List[BaseClassifier], message: str
) -> None:
    for classifier in classifiers:
        if classifier.label is None and classifier.error is None:
            classifier.error = message


def execute_test_cases(
    test_cases: Union[List[LLMTestCase], List[ConversationalTestCase]],
    metrics: Union[
        List[BaseMetric],
        List[BaseConversationalMetric],
    ],
    error_config: Optional[ErrorConfig] = ErrorConfig(),
    display_config: Optional[DisplayConfig] = DisplayConfig(),
    cache_config: Optional[CacheConfig] = CacheConfig(),
    identifier: Optional[str] = None,
    test_run_manager: Optional[TestRunManager] = None,
    _use_bar_indicator: bool = True,
    _is_assert_test: bool = False,
    classifiers: Optional[List[BaseClassifier]] = None,
) -> List[TestResult]:
    metrics = with_expectation_evaluators(metrics, test_cases)
    classifiers = list(classifiers or [])
    global_test_run_cache_manager.disable_write_cache = (
        cache_config.write_cache is False
    )

    if test_run_manager is None:
        test_run_manager = global_test_run_manager

    test_run_manager.save_to_disk = cache_config.write_cache
    test_run = test_run_manager.get_test_run(identifier=identifier)
    if test_run is None:
        # ensure we have a test_run ( in case it couldn't be loaded from disk )
        test_run_manager.create_test_run(identifier=identifier)
        test_run = test_run_manager.get_test_run(identifier=identifier)

    # capture once for inner closures
    hyperparameters = test_run.hyperparameters if test_run is not None else None

    if display_config.verbose_mode is not None:
        for metric in metrics:
            metric.verbose_mode = display_config.verbose_mode

    conversational_metrics: List[BaseConversationalMetric] = []
    llm_metrics: List[BaseMetric] = []
    for metric in metrics:
        metric.async_mode = False
        # Not elif: a metric that subclasses both runs on both kinds of case.
        if isinstance(metric, BaseMetric):
            llm_metrics.append(metric)
        if isinstance(metric, BaseConversationalMetric):
            conversational_metrics.append(metric)
    for classifier in classifiers:
        classifier.async_mode = False

    all_llm_metrics = llm_metrics
    all_conversational_metrics = conversational_metrics
    test_results: List[TestResult] = []

    def evaluate_test_cases(
        progress: Optional[Progress] = None, pbar_id: Optional[int] = None
    ):
        llm_test_case_count = -1
        conversational_test_case_count = -1
        show_metric_indicator = (
            display_config.show_indicator and not _use_bar_indicator
        )
        for i, test_case in enumerate(test_cases):
            llm_metrics = metrics_for_expectations(all_llm_metrics, test_case)
            conversational_metrics = metrics_for_expectations(
                all_conversational_metrics, test_case
            )
            # skip what we know we won't run
            if isinstance(test_case, LLMTestCase):
                if not llm_metrics and not classifiers:
                    update_pbar(progress, pbar_id)
                    continue
                per_case_total = len(llm_metrics) + len(classifiers)
            elif isinstance(test_case, ConversationalTestCase):
                if not conversational_metrics and not classifiers:
                    update_pbar(progress, pbar_id)
                    continue
                per_case_total = len(conversational_metrics) + len(classifiers)

            pbar_test_case_id = add_pbar(
                progress,
                f"    🎯 Evaluating test case #{i}",
                total=per_case_total,
            )

            metrics_for_case = (
                llm_metrics
                if (isinstance(test_case, LLMTestCase))
                else conversational_metrics
            )
            api_test_case = create_api_test_case(
                test_case=test_case,
                index=(
                    llm_test_case_count + 1
                    if (isinstance(test_case, LLMTestCase))
                    else (conversational_test_case_count + 1)
                ),
            )
            test_run_manager.start_streamed_test_case(
                api_test_case, metrics_for_case
            )
            emitted = [False] * len(metrics_for_case)
            index_of = {id(m): i for i, m in enumerate(metrics_for_case)}
            current_index = -1
            case_classifications: Optional[List[Classification]] = None
            start_time = time.perf_counter()
            deadline_timeout = get_per_task_timeout_seconds()
            deadline_token = set_outer_deadline(deadline_timeout)
            new_cached_test_case: CachedTestCase = None
            try:

                def _run_case():
                    nonlocal new_cached_test_case, current_index, llm_test_case_count, conversational_test_case_count, case_classifications
                    record_test_case(test_case)
                    for metric in metrics:
                        metric.error = None  # Reset metric error
                    _reset_classifiers(classifiers)

                    if isinstance(test_case, LLMTestCase):
                        llm_test_case_count += 1
                        cached_test_case = None
                        if cache_config.use_cache:
                            cached_test_case = global_test_run_cache_manager.get_cached_test_case(
                                test_case, hyperparameters
                            )

                        ##### Metric Calculation #####
                        new_cached_test_case = CachedTestCase()

                        batched_ids = {
                            id(metric)
                            for metric in measure_system_one_batch(
                                llm_metrics,
                                test_case,
                                cached_test_case=cached_test_case,
                                ignore_errors=error_config.ignore_errors,
                                skip_on_missing_params=error_config.skip_on_missing_params,
                                show_indicator=show_metric_indicator,
                                progress=progress,
                            )
                        }

                        for metric in llm_metrics:
                            current_index = index_of[id(metric)]
                            metric_data = None
                            if cached_test_case is not None:
                                cached_metric_data = Cache.get_metric_data(
                                    metric, cached_test_case
                                )
                                if cached_metric_data:
                                    metric_data = cached_metric_data.metric_data

                            if metric_data is None:
                                if id(metric) in batched_ids:
                                    if metric.skipped:
                                        continue
                                else:
                                    res = _execute_metric(
                                        metric=metric,
                                        test_case=test_case,
                                        show_metric_indicator=show_metric_indicator,
                                        in_component=False,
                                        error_config=error_config,
                                    )
                                    if res == "skip":
                                        continue
                                metric_data = create_metric_data(metric)

                            # here, we will check for an additional property on the flattened test cases to see if updating is necessary
                            api_test_case.update_metric_data(metric_data)
                            test_run_manager.stream_metric(
                                api_test_case, metric, metric_data
                            )
                            emitted[current_index] = True
                            if metric.error is None:
                                cache_metric_data = deepcopy(metric_data)
                                cache_metric_data.evaluation_cost = 0  # Cached metrics will have evaluation cost as 0, not None.
                                updated_cached_metric_data = CachedMetricData(
                                    metric_data=cache_metric_data,
                                    metric_configuration=Cache.create_metric_configuration(
                                        metric
                                    ),
                                )
                                new_cached_test_case.cached_metrics_data.append(
                                    updated_cached_metric_data
                                )
                            update_pbar(progress, pbar_test_case_id)

                        ##### Classification #####
                        for classifier in classifiers:
                            cached = Cache.get_classification(
                                classifier, cached_test_case
                            )
                            if cached is not None:
                                hydrate_classifier_from_cache(
                                    classifier, cached
                                )
                            else:
                                _execute_classifier(
                                    classifier=classifier,
                                    test_case=test_case,
                                    show_indicator=show_metric_indicator,
                                    in_component=False,
                                    error_config=error_config,
                                )
                            update_pbar(progress, pbar_test_case_id)
                        case_classifications = _collect_classifications(
                            classifiers, test_case, new_cached_test_case
                        )

                    # No caching for conversational metrics yet
                    elif isinstance(test_case, ConversationalTestCase):
                        conversational_test_case_count += 1
                        batched_ids = {
                            id(metric)
                            for metric in measure_system_one_batch(
                                conversational_metrics,
                                test_case,
                                ignore_errors=error_config.ignore_errors,
                                skip_on_missing_params=error_config.skip_on_missing_params,
                                show_indicator=show_metric_indicator,
                                progress=progress,
                            )
                        }
                        for metric in conversational_metrics:
                            current_index = index_of[id(metric)]
                            if id(metric) in batched_ids:
                                if metric.skipped:
                                    continue
                            else:
                                res = _execute_metric(
                                    metric=metric,
                                    test_case=test_case,
                                    show_metric_indicator=show_metric_indicator,
                                    in_component=False,
                                    error_config=error_config,
                                )
                                if res == "skip":
                                    continue

                            metric_data = create_metric_data(metric)
                            api_test_case.update_metric_data(metric_data)
                            test_run_manager.stream_metric(
                                api_test_case, metric, metric_data
                            )
                            emitted[current_index] = True
                            update_pbar(progress, pbar_test_case_id)

                        ##### Classification #####
                        for classifier in classifiers:
                            _execute_classifier(
                                classifier=classifier,
                                test_case=test_case,
                                show_indicator=show_metric_indicator,
                                in_component=False,
                                error_config=error_config,
                            )
                            update_pbar(progress, pbar_test_case_id)
                        case_classifications = _collect_classifications(
                            classifiers, test_case, None
                        )

                run_sync_with_timeout(_run_case, deadline_timeout)
            except (asyncio.TimeoutError, TimeoutError):

                msg = _timeout_msg("evaluating metric", deadline_timeout)
                for i, metric in enumerate(metrics_for_case):
                    if metric.skipped:
                        continue
                    # already finished or errored? leave it
                    if metric.success is not None or metric.error is not None:
                        continue
                    if i == current_index:
                        metric.success = False
                        metric.error = msg
                    elif i > current_index:
                        metric.success = False
                        metric.error = "Skipped due to case timeout."
                _mark_unfinished_classifiers(classifiers, msg)

                if not error_config.ignore_errors:
                    raise

            finally:
                try:
                    if (
                        isinstance(test_case, LLMTestCase)
                        and new_cached_test_case is not None
                    ):
                        ### Cache Test Run ###
                        global_test_run_cache_manager.cache_test_case(
                            test_case,
                            new_cached_test_case,
                            hyperparameters,
                        )
                        global_test_run_cache_manager.cache_test_case(
                            test_case,
                            new_cached_test_case,
                            hyperparameters,
                            to_temp=True,
                        )

                    # Attach MetricData for *all* metrics (finished or synthesized)
                    for i, metric in enumerate(metrics_for_case):
                        if metric.skipped:
                            continue
                        if not emitted[i]:
                            api_test_case.update_metric_data(
                                create_metric_data(metric)
                            )
                    # Same for classifiers if the case timed out mid-way
                    if classifiers and case_classifications is None:
                        case_classifications = _collect_classifications(
                            classifiers, test_case, None
                        )

                    elapsed = time.perf_counter() - start_time
                    api_test_case.update_run_duration(
                        elapsed if elapsed >= 0 else deadline_timeout
                    )
                    attach_classifications(api_test_case, case_classifications)
                    test_run_manager.update_test_run(api_test_case, test_case)
                    test_results.append(create_test_result(api_test_case))
                    update_pbar(progress, pbar_id)
                finally:
                    reset_outer_deadline(deadline_token)

    if display_config.show_indicator and _use_bar_indicator:
        progress = Progress(
            TextColumn("{task.description}"),
            BarColumn(bar_width=60),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            console=custom_console,
        )
        with progress:
            pbar_id = add_pbar(
                progress,
                f"Evaluating {len(test_cases)} test case(s) sequentially",
                total=len(test_cases),
            )
            evaluate_test_cases(progress=progress, pbar_id=pbar_id)
    else:
        evaluate_test_cases()

    return test_results


async def _cancel_pending_test_cases(
    tasks: List[asyncio.Task], group: Optional[asyncio.Future] = None
) -> None:
    pending: List[asyncio.Future] = [task for task in tasks if not task.done()]
    for task in pending:
        task.cancel()
    if group is not None:
        # Retrieve the original gather's exception without cancelling its children twice.
        pending.append(group)
    if not pending:
        return

    # Defer further cancellation until each case has released its slot.
    drain = asyncio.gather(*pending, return_exceptions=True)
    cancelled = None
    while not drain.done():
        try:
            await asyncio.shield(drain)
        except asyncio.CancelledError as exc:
            cancelled = exc
    if cancelled is not None:
        raise cancelled


async def _await_test_case_tasks(tasks: List[asyncio.Task]) -> None:
    group = asyncio.gather(*tasks)
    try:
        await asyncio.wait_for(
            asyncio.shield(group), timeout=get_gather_timeout()
        )
    except BaseException:
        await _cancel_pending_test_cases(tasks, group)
        raise


async def _throttle_test_cases(tasks: List[asyncio.Task], delay: float) -> None:
    try:
        await asyncio.sleep(delay)
    except asyncio.CancelledError:
        # Cancellation during scheduling never reaches the final gather.
        await _cancel_pending_test_cases(tasks)
        raise


async def a_execute_test_cases(
    test_cases: Union[List[LLMTestCase], List[ConversationalTestCase]],
    metrics: Union[
        List[BaseMetric],
        List[BaseConversationalMetric],
    ],
    error_config: Optional[ErrorConfig] = ErrorConfig(),
    display_config: Optional[DisplayConfig] = DisplayConfig(),
    cache_config: Optional[CacheConfig] = CacheConfig(),
    async_config: Optional[AsyncConfig] = AsyncConfig(),
    identifier: Optional[str] = None,
    test_run_manager: Optional[TestRunManager] = None,
    _use_bar_indicator: bool = True,
    _is_assert_test: bool = False,
    classifiers: Optional[List[BaseClassifier]] = None,
) -> List[TestResult]:
    metrics = with_expectation_evaluators(metrics, test_cases)
    classifiers = list(classifiers or [])
    semaphore = asyncio.Semaphore(async_config.max_concurrent)

    async def execute_with_semaphore(func: Callable, *args, **kwargs):
        async with semaphore:
            return await _await_with_outer_deadline(
                func, *args, timeout=get_per_task_timeout_seconds(), **kwargs
            )

    global_test_run_cache_manager.disable_write_cache = (
        cache_config.write_cache is False
    )
    if test_run_manager is None:
        test_run_manager = global_test_run_manager

    test_run_manager.save_to_disk = cache_config.write_cache
    test_run = test_run_manager.get_test_run(identifier=identifier)

    if display_config.verbose_mode is not None:
        for metric in metrics:
            metric.verbose_mode = display_config.verbose_mode

    llm_metrics: List[BaseMetric] = []
    conversational_metrics: List[BaseConversationalMetric] = []
    for metric in metrics:
        # Not elif: a metric that subclasses both runs on both kinds of case.
        if isinstance(metric, BaseMetric):
            llm_metrics.append(metric)
        if isinstance(metric, BaseConversationalMetric):
            conversational_metrics.append(metric)

    llm_test_case_counter = -1
    conversational_test_case_counter = -1
    test_results: List[Union[TestResult, LLMTestCase]] = []
    tasks = []

    if display_config.show_indicator and _use_bar_indicator:
        progress = Progress(
            TextColumn("{task.description}"),
            BarColumn(bar_width=60),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            console=custom_console,
        )
        pbar_id = add_pbar(
            progress,
            f"Evaluating {len(test_cases)} test case(s) in parallel",
            total=len(test_cases),
        )
        with progress:
            for test_case in test_cases:
                record_test_case(test_case)
                if isinstance(test_case, LLMTestCase):
                    if (
                        not has_metrics_for_case(llm_metrics, test_case)
                        and not classifiers
                    ):
                        update_pbar(progress, pbar_id)
                        continue

                    llm_test_case_counter += 1
                    copied_llm_metrics: List[BaseMetric] = copy_metrics(
                        metrics_for_expectations(llm_metrics, test_case)
                    )
                    task = execute_with_semaphore(
                        func=_a_execute_llm_test_cases,
                        metrics=copied_llm_metrics,
                        test_case=test_case,
                        test_run_manager=test_run_manager,
                        test_results=test_results,
                        count=llm_test_case_counter,
                        test_run=test_run,
                        ignore_errors=error_config.ignore_errors,
                        skip_on_missing_params=error_config.skip_on_missing_params,
                        use_cache=cache_config.use_cache,
                        show_indicator=display_config.show_indicator,
                        _use_bar_indicator=_use_bar_indicator,
                        _is_assert_test=_is_assert_test,
                        progress=progress,
                        pbar_id=pbar_id,
                        classifiers=copy_classifiers(classifiers),
                    )
                    tasks.append(asyncio.create_task(task))

                elif isinstance(test_case, ConversationalTestCase):
                    if (
                        not has_metrics_for_case(
                            conversational_metrics, test_case
                        )
                        and not classifiers
                    ):
                        update_pbar(progress, pbar_id)
                        continue
                    conversational_test_case_counter += 1

                    task = execute_with_semaphore(
                        func=_a_execute_conversational_test_cases,
                        metrics=copy_metrics(
                            metrics_for_expectations(
                                conversational_metrics, test_case
                            )
                        ),
                        test_case=test_case,
                        test_run_manager=test_run_manager,
                        test_results=test_results,
                        count=conversational_test_case_counter,
                        ignore_errors=error_config.ignore_errors,
                        skip_on_missing_params=error_config.skip_on_missing_params,
                        show_indicator=display_config.show_indicator,
                        _use_bar_indicator=_use_bar_indicator,
                        _is_assert_test=_is_assert_test,
                        progress=progress,
                        pbar_id=pbar_id,
                        classifiers=copy_classifiers(classifiers),
                    )
                    tasks.append(asyncio.create_task(task))

                await _throttle_test_cases(tasks, async_config.throttle_value)

            try:
                await _await_test_case_tasks(tasks)
            except (asyncio.TimeoutError, TimeoutError) as e:
                _log_gather_timeout(logger, exc=e)

                if not error_config.ignore_errors:
                    raise

    else:
        for test_case in test_cases:
            record_test_case(test_case)
            if isinstance(test_case, LLMTestCase):
                if (
                    not has_metrics_for_case(llm_metrics, test_case)
                    and not classifiers
                ):
                    continue
                llm_test_case_counter += 1

                copied_llm_metrics: List[BaseMetric] = copy_metrics(
                    metrics_for_expectations(llm_metrics, test_case)
                )
                task = execute_with_semaphore(
                    func=_a_execute_llm_test_cases,
                    metrics=copied_llm_metrics,
                    test_case=test_case,
                    test_run_manager=test_run_manager,
                    test_results=test_results,
                    count=llm_test_case_counter,
                    test_run=test_run,
                    ignore_errors=error_config.ignore_errors,
                    skip_on_missing_params=error_config.skip_on_missing_params,
                    use_cache=cache_config.use_cache,
                    _use_bar_indicator=_use_bar_indicator,
                    _is_assert_test=_is_assert_test,
                    show_indicator=display_config.show_indicator,
                    classifiers=copy_classifiers(classifiers),
                )
                tasks.append(asyncio.create_task((task)))

            elif isinstance(test_case, ConversationalTestCase):
                if (
                    not has_metrics_for_case(conversational_metrics, test_case)
                    and not classifiers
                ):
                    continue
                conversational_test_case_counter += 1
                copied_conversational_metrics: List[
                    BaseConversationalMetric
                ] = []
                copied_conversational_metrics = copy_metrics(
                    metrics_for_expectations(conversational_metrics, test_case)
                )
                task = execute_with_semaphore(
                    func=_a_execute_conversational_test_cases,
                    metrics=copied_conversational_metrics,
                    test_case=test_case,
                    test_run_manager=test_run_manager,
                    test_results=test_results,
                    count=conversational_test_case_counter,
                    ignore_errors=error_config.ignore_errors,
                    skip_on_missing_params=error_config.skip_on_missing_params,
                    _use_bar_indicator=_use_bar_indicator,
                    _is_assert_test=_is_assert_test,
                    show_indicator=display_config.show_indicator,
                    classifiers=copy_classifiers(classifiers),
                )
                tasks.append(asyncio.create_task((task)))

            await _throttle_test_cases(tasks, async_config.throttle_value)

        try:
            await _await_test_case_tasks(tasks)
        except (asyncio.TimeoutError, TimeoutError):
            if not error_config.ignore_errors:
                raise

    return test_results


async def _a_execute_llm_test_cases(
    metrics: List[BaseMetric],
    test_case: LLMTestCase,
    test_run_manager: TestRunManager,
    test_results: List[Union[TestResult, LLMTestCase]],
    count: int,
    test_run: TestRun,
    ignore_errors: bool,
    skip_on_missing_params: bool,
    use_cache: bool,
    show_indicator: bool,
    _use_bar_indicator: bool,
    _is_assert_test: bool,
    progress: Optional[Progress] = None,
    pbar_id: Optional[int] = None,
    classifiers: Optional[List[BaseClassifier]] = None,
):
    logger.info("in _a_execute_llm_test_cases")
    metrics = metrics_for_expectations(metrics, test_case)
    classifiers = list(classifiers or [])
    pbar_test_case_id = add_pbar(
        progress,
        f"    🎯 Evaluating test case #{count}",
        total=len(metrics) + len(classifiers),
    )
    show_metrics_indicator = show_indicator and not _use_bar_indicator

    cached_test_case = None
    for metric in metrics:
        metric.skipped = False
        metric.error = None  # Reset metric error
    _reset_classifiers(classifiers)

    # only use cache when NOT conversational test case
    if use_cache:
        cached_test_case = global_test_run_cache_manager.get_cached_test_case(
            test_case,
            test_run.hyperparameters,
        )

    ##### Metric Calculation #####
    api_test_case = create_api_test_case(
        test_case=test_case, index=count if not _is_assert_test else None
    )
    test_run_manager.start_streamed_test_case(api_test_case, metrics)
    try:
        new_cached_test_case: CachedTestCase = CachedTestCase()
        test_start_time = time.perf_counter()

        batched = await a_measure_system_one_batch(
            metrics,
            test_case,
            cached_test_case=cached_test_case,
            ignore_errors=ignore_errors,
            skip_on_missing_params=skip_on_missing_params,
            show_indicator=show_metrics_indicator,
            progress=progress,
        )
        if batched:
            update_pbar(progress, pbar_test_case_id, advance=len(batched))
        for metric in batched:
            test_run_manager.stream_metric(api_test_case, metric)
        batched_ids = {id(metric) for metric in batched}
        await measure_metrics_with_indicator(
            metrics=[m for m in metrics if id(m) not in batched_ids],
            test_case=test_case,
            cached_test_case=cached_test_case,
            skip_on_missing_params=skip_on_missing_params,
            ignore_errors=ignore_errors,
            show_indicator=show_metrics_indicator,
            pbar_eval_id=pbar_test_case_id,
            progress=progress,
            on_metric_measured=lambda metric: test_run_manager.stream_metric(
                api_test_case, metric
            ),
        )
        if classifiers:
            await classify_with_indicator(
                classifiers=classifiers,
                test_case=test_case,
                cached_test_case=cached_test_case,
                ignore_errors=ignore_errors,
                show_indicator=show_metrics_indicator,
                pbar_eval_id=pbar_test_case_id,
                progress=progress,
            )
    except asyncio.CancelledError:
        if get_settings().DEEPEVAL_DISABLE_TIMEOUTS:
            msg = (
                "Cancelled while evaluating metric. "
                "(DeepEval timeouts are disabled; this cancellation likely came from upstream orchestration or manual cancellation). "
                "Set DEEPEVAL_LOG_STACK_TRACES=1 for full traceback."
            )
        else:
            msg = (
                "Timed out/cancelled while evaluating metric. "
                "Increase DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE or set "
                "DEEPEVAL_LOG_STACK_TRACES=1 for full traceback."
            )
        for m in metrics:
            if getattr(m, "skipped", False):
                continue
            # If the task never finished and didn't set a terminal state, mark it now
            if getattr(m, "success", None) is None and not getattr(
                m, "error", None
            ):
                m.success = False
                m.error = msg
        _mark_unfinished_classifiers(classifiers, msg)
        if not ignore_errors:
            raise
    finally:
        for metric in metrics:
            if metric.skipped:
                continue

            metric_data = create_metric_data(metric)
            api_test_case.update_metric_data(metric_data)

            if metric.error is None:
                cache_metric_data = deepcopy(metric_data)
                cache_metric_data.evaluation_cost = (
                    0  # Create new copy and save 0 for cost
                )
                updated_cached_metric_data = CachedMetricData(
                    metric_data=cache_metric_data,
                    metric_configuration=Cache.create_metric_configuration(
                        metric
                    ),
                )
                new_cached_test_case.cached_metrics_data.append(
                    updated_cached_metric_data
                )

        case_classifications = _collect_classifications(
            classifiers, test_case, new_cached_test_case
        )

        test_end_time = time.perf_counter()
        run_duration = test_end_time - test_start_time
        # Quick hack to check if all metrics were from cache
        if run_duration < 1:
            run_duration = 0
        api_test_case.update_run_duration(run_duration)

        ### Update Test Run ###
        attach_classifications(api_test_case, case_classifications)
        test_run_manager.update_test_run(api_test_case, test_case)

        ### Cache Test Run ###
        global_test_run_cache_manager.cache_test_case(
            test_case,
            new_cached_test_case,
            test_run.hyperparameters,
        )
        global_test_run_cache_manager.cache_test_case(
            test_case,
            new_cached_test_case,
            test_run.hyperparameters,
            to_temp=True,
        )

        test_results.append(create_test_result(api_test_case))
        update_pbar(progress, pbar_id)


async def _a_execute_conversational_test_cases(
    metrics: List[Union[BaseMetric, BaseConversationalMetric]],
    test_case: ConversationalTestCase,
    test_run_manager: TestRunManager,
    test_results: List[Union[TestResult, LLMTestCase]],
    count: int,
    ignore_errors: bool,
    skip_on_missing_params: bool,
    show_indicator: bool,
    _use_bar_indicator: bool,
    _is_assert_test: bool,
    progress: Optional[Progress] = None,
    pbar_id: Optional[int] = None,
    classifiers: Optional[List[BaseClassifier]] = None,
):
    metrics = metrics_for_expectations(metrics, test_case)
    classifiers = list(classifiers or [])
    show_metrics_indicator = show_indicator and not _use_bar_indicator
    pbar_test_case_id = add_pbar(
        progress,
        f"    🎯 Evaluating test case #{count}",
        total=len(metrics) + len(classifiers),
    )

    for metric in metrics:
        metric.skipped = False
        metric.error = None  # Reset metric error
    _reset_classifiers(classifiers)

    api_test_case: ConversationalApiTestCase = create_api_test_case(
        test_case=test_case, index=count if not _is_assert_test else None
    )
    test_run_manager.start_streamed_test_case(api_test_case, metrics)

    test_start_time = time.perf_counter()

    try:
        batched = await a_measure_system_one_batch(
            metrics,
            test_case,
            ignore_errors=ignore_errors,
            skip_on_missing_params=skip_on_missing_params,
            show_indicator=show_metrics_indicator,
            progress=progress,
        )
        if batched:
            update_pbar(progress, pbar_test_case_id, advance=len(batched))
        for metric in batched:
            test_run_manager.stream_metric(api_test_case, metric)
        batched_ids = {id(metric) for metric in batched}
        await measure_metrics_with_indicator(
            metrics=[m for m in metrics if id(m) not in batched_ids],
            test_case=test_case,
            cached_test_case=None,
            skip_on_missing_params=skip_on_missing_params,
            ignore_errors=ignore_errors,
            show_indicator=show_metrics_indicator,
            pbar_eval_id=pbar_test_case_id,
            progress=progress,
            on_metric_measured=lambda metric: test_run_manager.stream_metric(
                api_test_case, metric
            ),
        )
        if classifiers:
            await classify_with_indicator(
                classifiers=classifiers,
                test_case=test_case,
                cached_test_case=None,
                ignore_errors=ignore_errors,
                show_indicator=show_metrics_indicator,
                pbar_eval_id=pbar_test_case_id,
                progress=progress,
            )

    except asyncio.CancelledError:
        if get_settings().DEEPEVAL_DISABLE_TIMEOUTS:
            msg = (
                "Cancelled while evaluating metric. "
                "(DeepEval timeouts are disabled; this cancellation likely came from upstream orchestration or manual cancellation). "
                "Set DEEPEVAL_LOG_STACK_TRACES=1 for full traceback."
            )
        else:
            msg = (
                "Timed out/cancelled while evaluating metric. "
                "Increase DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE or set "
                "DEEPEVAL_LOG_STACK_TRACES=1 for full traceback."
            )
        for m in metrics:
            if getattr(m, "skipped", False):
                continue
            # If the task never finished and didn't set a terminal state, mark it now
            if getattr(m, "success", None) is None and not getattr(
                m, "error", None
            ):
                m.success = False
                m.error = msg
        _mark_unfinished_classifiers(classifiers, msg)
        if not ignore_errors:
            raise

    finally:
        for metric in metrics:
            if metric.skipped:
                continue

            metric_data = create_metric_data(metric)
            api_test_case.update_metric_data(metric_data)

        case_classifications = _collect_classifications(
            classifiers, test_case, None
        )

        test_end_time = time.perf_counter()
        if len(metrics) > 0 or len(classifiers) > 0:
            run_duration = test_end_time - test_start_time
            api_test_case.update_run_duration(run_duration)

        ### Update Test Run ###
        attach_classifications(api_test_case, case_classifications)
        test_run_manager.update_test_run(api_test_case, test_case)

        test_results.append(create_test_result(api_test_case))
        update_pbar(progress, pbar_id)


async def _evaluate_test_case_pairs(
    test_case_pairs: List[TestCaseMetricPair],
    test_run: TestRun,
    test_run_manager: TestRunManager,
    test_results: List[TestResult],
    ignore_errors: bool,
    skip_on_missing_params: bool,
    show_indicator: bool,
    verbose_mode: Optional[bool],
    _use_bar_indicator: bool,
    _is_assert_test: bool,
    progress: Optional[Progress],
    pbar_id: Optional[int],
    throttle_value: int,
    max_concurrent: int,
):
    semaphore = asyncio.Semaphore(max_concurrent)

    async def execute_with_semaphore(func: Callable, *args, **kwargs):
        async with semaphore:
            return await _await_with_outer_deadline(
                func, *args, timeout=get_per_task_timeout_seconds(), **kwargs
            )

    tasks = []
    for count, test_case_pair in enumerate(test_case_pairs):
        record_test_case(test_case_pair.test_case)
        if len(test_case_pair.metrics) == 0:
            update_pbar(progress, pbar_id)
            continue
        if verbose_mode is not None:
            for metric in test_case_pair.metrics:
                metric.verbose_mode = verbose_mode
        copied_llm_metrics: List[BaseMetric] = copy_metrics(
            test_case_pair.metrics
        )
        task = execute_with_semaphore(
            func=_a_execute_llm_test_cases,
            metrics=copied_llm_metrics,
            test_case=test_case_pair.test_case,
            test_run_manager=test_run_manager,
            test_results=test_results,
            count=count,
            test_run=test_run,
            ignore_errors=ignore_errors,
            skip_on_missing_params=skip_on_missing_params,
            use_cache=False,
            show_indicator=show_indicator,
            _use_bar_indicator=_use_bar_indicator,
            _is_assert_test=_is_assert_test,
            progress=progress,
            pbar_id=pbar_id,
        )
        tasks.append(asyncio.create_task(task))
        await _throttle_test_cases(tasks, throttle_value)

    await _await_test_case_tasks(tasks)
