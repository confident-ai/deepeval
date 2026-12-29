from asyncio import Task
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterator,
    List,
    Optional,
    Tuple,
    Union,
    Literal,
)
from dataclasses import dataclass, field
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
import json
import csv
import os
import datetime
import time
import ast

from deepeval.confident.api import (
    Api,
    Endpoints,
    HttpMethods,
    config_fields,
    request_body,
    resolve_id_by_alias,
)
from deepeval.confident.types import UNSET, clearable
from deepeval.confident.ingestion import (
    AssignmentConfig,
    FilterSet,
    IngestionDataModel,
    IngestionTaskSummary,
)
from deepeval.dataset.utils import (
    DELIMITER,
    _open_export_file,
    TOOLS_DELIMITER,
    coerce_to_task,
    convert_test_cases_to_goldens,
    convert_goldens_to_test_cases,
    convert_convo_goldens_to_convo_test_cases,
    convert_convo_test_cases_to_convo_goldens,
    format_turns,
    parse_turns,
    persona_kwargs,
    serialize_persona,
    serialize_golden_for_api,
    serialize_retrieval_context,
    strip_local_golden_fields,
    join_context,
    join_retrieval_context,
    reconstruct_retrieval_context,
    trimAndLoadJson,
)
from deepeval.dataset.api import (
    APIDataset,
    DatasetHttpResponse,
    APIQueueDataset,
    DatasetVersion,
    DatasetVersionsHttpResponse,
    CreateDatasetVersionHttpResponse,
    DatasetEvaluationRun,
    DatasetIngestionTask,
    DatasetSummary,
    GenerationConfig,
    GoldenConfig,
    GoldenField,
    TransformerConfig,
    golden_field_flags,
)
from deepeval.dataset.golden import Golden, ConversationalGolden
from deepeval.prompt import Prompt
from deepeval.evaluate.console_report import render_and_export_report
from deepeval.metrics.base_metric import BaseMetric
from deepeval.telemetry import (
    Entrypoint,
    capture_evaluation_run,
)
from deepeval.test_case import (
    LLMTestCase,
    ConversationalTestCase,
    ToolCall,
)
from deepeval.test_run.hyperparameters import (
    process_hyperparameters,
    process_prompts,
)
from deepeval.test_run.test_run import TEMP_FILE_PATH
from deepeval.utils import (
    convert_keys_to_snake_case,
    get_is_running_deepeval,
    get_or_create_event_loop,
    open_browser,
    print_success,
)
from deepeval.test_run import (
    global_test_run_manager,
)

from deepeval.tracing import trace_manager

if TYPE_CHECKING:
    from deepeval.evaluate.configs import (
        AsyncConfig,
        DisplayConfig,
        CacheConfig,
        ErrorConfig,
    )


valid_file_types = ["csv", "json", "jsonl"]


def _parse_column(df, col_name, parse):
    """Map a CSV column through ``parse``, or ``None`` for every row when the
    file has no such column. An absent column must not become an empty list, or
    a metric requiring that field passes its parameter check with nothing."""
    if col_name is None or col_name not in df.columns:
        return [None] * len(df)
    return [parse(value) for value in df[col_name].values]


def _dump_expected_tools(golden: ConversationalGolden) -> Optional[List[Dict]]:
    if golden.expected_tools is None:
        return None
    return [
        tool.model_dump(mode="json", by_alias=True, exclude_none=True)
        for tool in golden.expected_tools
    ]


@dataclass
class EvaluationDataset:
    _multi_turn: bool = field(default=False)
    _alias: Union[str, None] = field(default=None)
    _id: Union[str, None] = field(default=None)
    _version: Union[str, None] = field(default=None)

    _goldens: List[Golden] = field(default_factory=[], repr=None)
    _conversational_goldens: List[ConversationalGolden] = field(
        default_factory=[], repr=None
    )

    _llm_test_cases: List[LLMTestCase] = field(default_factory=[], repr=None)
    _conversational_test_cases: List[ConversationalTestCase] = field(
        default_factory=[], repr=None
    )

    def __init__(
        self,
        goldens: Union[List[Golden], List[ConversationalGolden]] = [],
        confident_api_key: Optional[str] = None,
    ):
        self._alias = None
        self._id = None
        self._version = None
        self.confident_api_key = confident_api_key
        if len(goldens) > 0:
            self._multi_turn = (
                True if isinstance(goldens[0], ConversationalGolden) else False
            )

        self._goldens = []
        self._conversational_goldens = []
        for golden in goldens:
            golden._dataset_rank = len(goldens)
            if self._multi_turn:
                self._add_conversational_golden(golden)
            else:
                self._add_golden(golden)

        self._llm_test_cases = []
        self._conversational_test_cases = []

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(test_cases={self.test_cases}, "
            f"goldens={self.goldens}, "
            f"_alias={self._alias}, _id={self._id}, _version={self._version}, _multi_turn={self._multi_turn})"
        )

    @property
    def goldens(self) -> Union[List[Golden], List[ConversationalGolden]]:
        if self._multi_turn:
            return self._conversational_goldens

        return self._goldens

    @goldens.setter
    def goldens(
        self,
        goldens: Union[List[Golden], List[ConversationalGolden]],
    ):
        goldens_list = self._goldens
        conversational_goldens_list = self._conversational_goldens
        multi_turn = self._multi_turn
        self._goldens = []
        self._conversational_goldens = []
        try:
            for golden in goldens:
                if not isinstance(golden, Golden) and not isinstance(
                    golden, ConversationalGolden
                ):
                    raise TypeError(
                        "Your goldens must be instances of either ConversationalGolden or Golden"
                    )

                golden._dataset_alias = self._alias
                golden._dataset_id = self._id
                golden._dataset_version = self._version
                golden._dataset_rank = len(goldens)
                if self._multi_turn:
                    self._add_conversational_golden(golden)
                else:
                    self.add_golden(golden)
        except Exception as e:
            self._goldens = goldens_list
            self._conversational_goldens = conversational_goldens_list
            self._multi_turn = multi_turn
            raise e

    @property
    def test_cases(
        self,
    ) -> Union[List[LLMTestCase], List[ConversationalTestCase]]:
        if self._multi_turn:
            return self._conversational_test_cases

        return self._llm_test_cases

    @test_cases.setter
    def test_cases(
        self,
        test_cases: Union[List[LLMTestCase], List[ConversationalTestCase]],
    ):
        llm_test_cases = []
        conversational_test_cases = []
        for test_case in test_cases:
            if not isinstance(test_case, LLMTestCase) and not isinstance(
                test_case, ConversationalTestCase
            ):
                continue

            test_case._dataset_alias = self._alias
            test_case._dataset_id = self._id
            test_case._dataset_version = self._version
            if isinstance(test_case, LLMTestCase):
                test_case._dataset_rank = len(llm_test_cases)
                llm_test_cases.append(test_case)
            elif isinstance(test_case, ConversationalTestCase):
                test_case._dataset_rank = len(conversational_test_cases)
                conversational_test_cases.append(test_case)

        self._llm_test_cases = llm_test_cases
        self._conversational_test_cases = conversational_test_cases

    def add_test_case(
        self,
        test_case: Union[LLMTestCase, ConversationalTestCase],
    ):
        test_case._dataset_alias = self._alias
        test_case._dataset_id = self._id
        test_case._dataset_version = self._version
        if isinstance(test_case, LLMTestCase):
            if self._conversational_goldens or self._conversational_test_cases:
                raise TypeError(
                    "You cannot add 'LLMTestCase' to a multi-turn dataset."
                )
            test_case._dataset_rank = len(self._llm_test_cases)
            self._llm_test_cases.append(test_case)
        elif isinstance(test_case, ConversationalTestCase):
            if self._goldens or self._llm_test_cases:
                raise TypeError(
                    "You cannot add 'ConversationalTestCase' to a single-turn dataset."
                )
            self._multi_turn = True
            test_case._dataset_rank = len(self._conversational_test_cases)
            self._conversational_test_cases.append(test_case)

    def add_golden(self, golden: Union[Golden, ConversationalGolden]):
        if isinstance(golden, Golden):
            if self._conversational_goldens or self._conversational_test_cases:
                raise TypeError(
                    "You cannot add 'Golden' to a multi-turn dataset."
                )
            self._add_golden(golden)
        else:
            if self._goldens or self._llm_test_cases:
                raise TypeError(
                    "You cannot add 'ConversationalGolden' to a single-turn dataset."
                )
            self._multi_turn = True
            self._add_conversational_golden(golden)

    def _add_golden(self, golden: Union[Golden, ConversationalGolden]):
        if isinstance(golden, Golden):
            self._goldens.append(golden)
        else:
            raise TypeError(
                "You cannot add a multi-turn ConversationalGolden to a single-turn dataset. You can only add a Golden."
            )

    def _add_conversational_golden(
        self, golden: Union[Golden, ConversationalGolden]
    ):
        if isinstance(golden, ConversationalGolden):
            self._conversational_goldens.append(golden)
        else:
            raise TypeError(
                "You cannot add a single-turn Golden to a multi-turn dataset. You can only add a ConversationalGolden."
            )

    def add_test_cases_from_csv_file(
        self,
        file_path: str,
        input_col_name: str,
        actual_output_col_name: str,
        expected_output_col_name: Optional[str] = "expected_output",
        context_col_name: Optional[str] = "context",
        context_col_delimiter: str = DELIMITER,
        retrieval_context_col_name: Optional[str] = "retrieval_context",
        retrieval_context_col_delimiter: str = DELIMITER,
        tools_called_col_name: Optional[str] = "tools_called",
        tools_called_col_delimiter: str = TOOLS_DELIMITER,
        expected_tools_col_name: Optional[str] = "expected_tools",
        expected_tools_col_delimiter: str = TOOLS_DELIMITER,
        additional_metadata_col_name: Optional[str] = "additional_metadata",
    ):
        """
        Load test cases from a CSV file.

        This method reads a CSV file, extracting test case data based on specified column names. It creates LLMTestCase objects for each row in the CSV and adds them to the Dataset instance. The context data, if provided, is expected to be a delimited string in the CSV, which this method will parse into a list.

        Args:
            file_path (str): Path to the CSV file containing the test cases.
            input_col_name (str): The column name in the CSV corresponding to the input for the test case.
            actual_output_col_name (str): The column name in the CSV corresponding to the actual output for the test case.
            expected_output_col_name (str, optional): The column name in the CSV corresponding to the expected output for the test case. Defaults to None.
            context_col_name (str, optional): The column name in the CSV corresponding to the context for the test case. Defaults to None.
            context_col_delimiter (str, optional): The delimiter used to separate items in the context list within the CSV file. Defaults to '|'.
            retrieval_context_col_name (str, optional): The column name in the CSV corresponding to the retrieval context for the test case. Defaults to None.
            retrieval_context_col_delimiter (str, optional): The delimiter used to separate items in the retrieval context list within the CSV file. Defaults to '|'.
            additional_metadata_col_name (str, optional): The column name in the CSV corresponding to additional metadata for the test case. Defaults to None.

        Returns:
            None: The method adds test cases to the Dataset instance but does not return anything.

        Raises:
            FileNotFoundError: If the CSV file specified by `file_path` cannot be found.
            pd.errors.EmptyDataError: If the CSV file is empty.
            KeyError: If one or more specified columns are not found in the CSV file.

        Note:
            The CSV file is expected to contain columns as specified in the arguments. Each row in the file represents a single test case. The method assumes the file is properly formatted and the specified columns exist. For context data represented as lists in the CSV, ensure the correct delimiter is specified.
        """
        try:
            import pandas as pd
        except ModuleNotFoundError:
            raise ModuleNotFoundError(
                "Please install pandas to use this method. 'pip install pandas'"
            )

        def get_column_data(df: pd.DataFrame, col_name: str, default=None):
            return (
                df[col_name].values
                if col_name in df.columns
                else [default] * len(df)
            )

        df = pd.read_csv(file_path)
        # Convert np.nan (default for missing values in pandas) to None for compatibility with Python and Pydantic
        df = df.astype(object).where(pd.notna(df), None)

        inputs = get_column_data(df, input_col_name)
        actual_outputs = get_column_data(df, actual_output_col_name)
        expected_outputs = get_column_data(
            df, expected_output_col_name, default=None
        )

        def parse_tools(value, field: str):
            if not value:
                return []
            try:
                return [ToolCall(**tool) for tool in trimAndLoadJson(value)]
            except ValueError as e:
                raise ValueError(f"Error processing {field}: {e}")

        contexts = _parse_column(
            df,
            context_col_name,
            lambda value: value.split(context_col_delimiter) if value else [],
        )
        retrieval_contexts = _parse_column(
            df,
            retrieval_context_col_name,
            lambda value: (
                reconstruct_retrieval_context(
                    value.split(retrieval_context_col_delimiter)
                )
                if value
                else []
            ),
        )
        tools_called = _parse_column(
            df,
            tools_called_col_name,
            lambda value: parse_tools(value, "tools_called"),
        )
        expected_tools = _parse_column(
            df,
            expected_tools_col_name,
            lambda value: parse_tools(value, "expected_tools"),
        )
        metadatas = _parse_column(
            df,
            additional_metadata_col_name,
            lambda value: ast.literal_eval(value) if value else None,
        )

        expectations_values = _parse_column(
            df,
            "expectations",
            lambda value: trimAndLoadJson(value) if value else None,
        )

        for (
            expectations,
            input,
            actual_output,
            expected_output,
            context,
            retrieval_context,
            tools_called,
            expected_tools,
            metadata,
        ) in zip(
            expectations_values,
            inputs,
            actual_outputs,
            expected_outputs,
            contexts,
            retrieval_contexts,
            tools_called,
            expected_tools,
            metadatas,
        ):
            self.add_test_case(
                LLMTestCase(
                    expectations=expectations,
                    input=input,
                    actual_output=actual_output,
                    expected_output=expected_output,
                    context=context,
                    retrieval_context=retrieval_context,
                    tools_called=tools_called,
                    expected_tools=expected_tools,
                    metadata=metadata,
                )
            )

    def add_test_cases_from_json_file(
        self,
        file_path: str,
        input_key_name: str,
        actual_output_key_name: str,
        expected_output_key_name: Optional[str] = None,
        context_key_name: Optional[str] = None,
        retrieval_context_key_name: Optional[str] = None,
        tools_called_key_name: Optional[str] = None,
        expected_tools_key_name: Optional[str] = None,
        addtional_metadata_key_name: Optional[str] = None,
        encoding_type: str = "utf-8",
    ):
        """
        Load test cases from a JSON file.

        This method reads a JSON file containing a list of objects, each representing a test case. It extracts the necessary information based on specified key names and creates LLMTestCase objects to add to the Dataset instance.

        Args:
            file_path (str): Path to the JSON file containing the test cases.
            input_key_name (str): The key name in the JSON objects corresponding to the input for the test case.
            actual_output_key_name (str): The key name in the JSON objects corresponding to the actual output for the test case.
            expected_output_key_name (str, optional): The key name in the JSON objects corresponding to the expected output for the test case. Defaults to None.
            context_key_name (str, optional): The key name in the JSON objects corresponding to the context for the test case. Defaults to None.
            retrieval_context_key_name (str, optional): The key name in the JSON objects corresponding to the retrieval context for the test case. Defaults to None.

        Returns:
            None: The method adds test cases to the Dataset instance but does not return anything.

        Raises:
            FileNotFoundError: If the JSON file specified by `file_path` cannot be found.
            ValueError: If the JSON file is not valid or if required keys (input and actual output) are missing in one or more JSON objects.

        Note:
            The JSON file should be structured as a list of objects, with each object containing the required keys. The method assumes the file format and keys are correctly defined and present.
        """
        try:
            with open(file_path, "r", encoding=encoding_type) as file:
                json_list = json.load(file)
        except FileNotFoundError:
            raise FileNotFoundError(f"The file {file_path} was not found.")
        except json.JSONDecodeError:
            raise ValueError(f"The file {file_path} is not a valid JSON file.")

        # Process each JSON object
        for json_obj in json_list:
            if (
                input_key_name not in json_obj
                or actual_output_key_name not in json_obj
            ):
                raise ValueError(
                    "Required fields are missing in one or more JSON objects"
                )

            input = json_obj[input_key_name]
            actual_output = json_obj[actual_output_key_name]
            expected_output = json_obj.get(expected_output_key_name)
            context = json_obj.get(context_key_name)
            retrieval_context = reconstruct_retrieval_context(
                json_obj.get(retrieval_context_key_name)
            )
            # A key that is present but null (as save_as writes for goldens
            # without tools) means no tools, same as a missing key.
            tools_called_data = json_obj.get(tools_called_key_name) or []
            tools_called = [ToolCall(**tool) for tool in tools_called_data]
            expected_tools_data = json_obj.get(expected_tools_key_name) or []
            expected_tools = [ToolCall(**tool) for tool in expected_tools_data]
            # additional_metadata = json_obj.get(addtional_metadata_key_name)

            self.add_test_case(
                LLMTestCase(
                    expectations=json_obj.get("expectations"),
                    input=input,
                    actual_output=actual_output,
                    expected_output=expected_output,
                    context=context,
                    retrieval_context=retrieval_context,
                    tools_called=tools_called,
                    expected_tools=expected_tools,
                    # additional_metadata=additional_metadata,
                )
            )

    def add_test_cases_from_jsonl_file(
        self,
        file_path: str,
        input_key_name: str = "input",
        actual_output_key_name: str = "actual_output",
        **kwargs: Any,
    ) -> None:
        """Append test cases from a single-turn or conversational JSONL file.

        Additional keyword arguments, including key names, delimiters and
        encoding_type, are forwarded to add_goldens_from_jsonl_file.
        """
        loaded = EvaluationDataset()
        loaded.add_goldens_from_jsonl_file(
            file_path,
            input_key_name=input_key_name,
            actual_output_key_name=actual_output_key_name,
            **kwargs,
        )
        if loaded._multi_turn:
            for conversation in convert_convo_goldens_to_convo_test_cases(
                loaded._conversational_goldens
            ):
                self.add_test_case(conversation)
        else:
            cases = convert_goldens_to_test_cases(loaded._goldens)
            for golden, case in zip(loaded._goldens, cases):
                case.custom_column_key_values = golden.custom_column_key_values
                self.add_test_case(case)

    def add_goldens_from_csv_file(
        self,
        file_path: str,
        input_col_name: Optional[str] = "input",
        actual_output_col_name: Optional[str] = "actual_output",
        expected_output_col_name: Optional[str] = "expected_output",
        context_col_name: Optional[str] = "context",
        context_col_delimiter: str = DELIMITER,
        retrieval_context_col_name: Optional[str] = "retrieval_context",
        retrieval_context_col_delimiter: str = DELIMITER,
        tools_called_col_name: Optional[str] = "tools_called",
        tools_called_col_delimiter: str = TOOLS_DELIMITER,
        expected_tools_col_name: Optional[str] = "expected_tools",
        expected_tools_col_delimiter: str = TOOLS_DELIMITER,
        token_cost_col_name: Optional[str] = "token_cost",
        input_token_count_col_name: Optional[str] = "input_token_count",
        output_token_count_col_name: Optional[str] = "output_token_count",
        comments_key_name: str = "comments",
        name_key_name: str = "name",
        source_file_col_name: Optional[str] = "source_file",
        additional_metadata_col_name: Optional[str] = "additional_metadata",
        custom_column_key_values_col_name: Optional[
            str
        ] = "custom_column_key_values",
        scenario_col_name: Optional[str] = "scenario",
        turns_col_name: Optional[str] = "turns",
        expected_outcome_col_name: Optional[str] = "expected_outcome",
        user_description_col_name: Optional[str] = "user_description",
    ):
        try:
            import pandas as pd
        except ModuleNotFoundError:
            raise ModuleNotFoundError(
                "Please install pandas to use this method. 'pip install pandas'"
            )

        def get_column_data(df: pd.DataFrame, col_name: str, default=None):
            return (
                df[col_name].values
                if col_name in df.columns
                else [default] * len(df)
            )

        df = (
            pd.read_csv(file_path)
            .astype(object)
            .where(pd.notna(pd.read_csv(file_path)), None)
        )

        inputs = get_column_data(df, input_col_name)
        actual_outputs = get_column_data(
            df, actual_output_col_name, default=None
        )
        expected_outputs = get_column_data(
            df, expected_output_col_name, default=None
        )

        def parse_tools(value, delimiter: str):
            if not value:
                return []
            try:
                return [ToolCall(**tool) for tool in trimAndLoadJson(value)]
            except (ValueError, json.JSONDecodeError):
                # Fallback to simple split on delimiter
                return value.split(delimiter)

        contexts = _parse_column(
            df,
            context_col_name,
            lambda value: value.split(context_col_delimiter) if value else [],
        )
        retrieval_contexts = _parse_column(
            df,
            retrieval_context_col_name,
            lambda value: (
                reconstruct_retrieval_context(
                    value.split(retrieval_context_col_delimiter)
                )
                if value
                else []
            ),
        )
        tools_called = _parse_column(
            df,
            tools_called_col_name,
            lambda value: parse_tools(value, tools_called_col_delimiter),
        )
        expected_tools_cells = get_column_data(df, expected_tools_col_name)
        token_costs = get_column_data(df, token_cost_col_name)
        input_token_counts = get_column_data(df, input_token_count_col_name)
        output_token_counts = get_column_data(df, output_token_count_col_name)

        comments = get_column_data(df, comments_key_name)
        name = get_column_data(df, name_key_name)
        source_files = get_column_data(df, source_file_col_name)

        def parse_mapping(value):
            if not value:
                return None
            try:
                return trimAndLoadJson(value)
            except (ValueError, json.JSONDecodeError):
                # Tolerate a cell written as a Python dict literal.
                return ast.literal_eval(value)

        metadatas = _parse_column(
            df, additional_metadata_col_name, parse_mapping
        )
        custom_column_key_values = _parse_column(
            df, custom_column_key_values_col_name, parse_mapping
        )
        scenarios = get_column_data(df, scenario_col_name)
        turns_raw = get_column_data(df, turns_col_name)
        expected_outcomes = get_column_data(df, expected_outcome_col_name)
        user_descriptions = get_column_data(df, user_description_col_name)

        expectations_values = _parse_column(
            df,
            "expectations",
            lambda value: trimAndLoadJson(value) if value else None,
        )

        for (
            expectations,
            input,
            actual_output,
            expected_output,
            context,
            retrieval_context,
            tools_called,
            expected_tools,
            token_cost,
            input_token_count,
            output_token_count,
            comments,
            name,
            source_file,
            metadata,
            custom_columns,
            scenario,
            turns,
            expected_outcome,
            user_description,
        ) in zip(
            expectations_values,
            inputs,
            actual_outputs,
            expected_outputs,
            contexts,
            retrieval_contexts,
            tools_called,
            expected_tools_cells,
            token_costs,
            input_token_counts,
            output_token_counts,
            comments,
            name,
            source_files,
            metadatas,
            custom_column_key_values,
            scenarios,
            turns_raw,
            expected_outcomes,
            user_descriptions,
        ):
            if scenario:
                parsed_turns = parse_turns(turns) if turns else []
                self.add_golden(
                    ConversationalGolden(
                        expectations=expectations,
                        scenario=scenario,
                        turns=parsed_turns,
                        expected_outcome=expected_outcome,
                        expected_tools=(
                            trimAndLoadJson(expected_tools)
                            if expected_tools
                            else None
                        ),
                        user_description=user_description,
                        context=context,
                        comments=comments,
                        name=name,
                        additional_metadata=metadata,
                        custom_column_key_values=custom_columns,
                    )
                )
            else:
                self.add_golden(
                    Golden(
                        expectations=expectations,
                        input=input,
                        actual_output=actual_output,
                        expected_output=expected_output,
                        context=context,
                        retrieval_context=retrieval_context,
                        tools_called=tools_called,
                        expected_tools=(
                            parse_tools(
                                expected_tools, expected_tools_col_delimiter
                            )
                            if expected_tools_col_name in df.columns
                            else None
                        ),
                        token_cost=token_cost,
                        input_token_count=input_token_count,
                        output_token_count=output_token_count,
                        additional_metadata=metadata,
                        custom_column_key_values=custom_columns,
                        source_file=source_file,
                        comments=comments,
                        name=name,
                    )
                )

    def add_goldens_from_json_file(
        self,
        file_path: str,
        input_key_name: str = "input",
        actual_output_key_name: Optional[str] = "actual_output",
        expected_output_key_name: Optional[str] = "expected_output",
        context_key_name: Optional[str] = "context",
        retrieval_context_key_name: Optional[str] = "retrieval_context",
        tools_called_key_name: Optional[str] = "tools_called",
        expected_tools_key_name: Optional[str] = "expected_tools",
        token_cost_key_name: Optional[str] = "token_cost",
        input_token_count_key_name: Optional[str] = "input_token_count",
        output_token_count_key_name: Optional[str] = "output_token_count",
        comments_key_name: str = "comments",
        name_key_name: str = "name",
        source_file_key_name: Optional[str] = "source_file",
        additional_metadata_key_name: Optional[str] = "additional_metadata",
        custom_column_key_values_key_name: Optional[
            str
        ] = "custom_column_key_values",
        scenario_key_name: Optional[str] = "scenario",
        turns_key_name: Optional[str] = "turns",
        expected_outcome_key_name: Optional[str] = "expected_outcome",
        user_description_key_name: Optional[str] = "user_description",
        persona_key_name: Optional[str] = "persona",
        encoding_type: str = "utf-8",
    ):
        try:
            with open(file_path, "r", encoding=encoding_type) as file:
                json_list = json.load(file)
        except FileNotFoundError:
            raise FileNotFoundError(f"The file {file_path} was not found.")
        except json.JSONDecodeError:
            raise ValueError(f"The file {file_path} is not a valid JSON file.")

        for json_obj in json_list:
            if scenario_key_name in json_obj and json_obj[scenario_key_name]:
                scenario = json_obj.get(scenario_key_name)
                turns = json_obj.get(turns_key_name, [])
                expected_outcome = json_obj.get(expected_outcome_key_name)
                user_description = json_obj.get(user_description_key_name)
                context = json_obj.get(context_key_name)
                comments = json_obj.get(comments_key_name)
                name = json_obj.get(name_key_name)
                parsed_turns = parse_turns(turns) if turns else []
                metadata = json_obj.get(additional_metadata_key_name)
                custom_columns = json_obj.get(custom_column_key_values_key_name)

                self.add_golden(
                    ConversationalGolden(
                        expectations=json_obj.get("expectations"),
                        scenario=scenario,
                        turns=parsed_turns,
                        expected_outcome=expected_outcome,
                        expected_tools=json_obj.get(expected_tools_key_name),
                        **persona_kwargs(
                            json_obj.get(persona_key_name), user_description
                        ),
                        context=context,
                        comments=comments,
                        name=name,
                        additional_metadata=metadata,
                        custom_column_key_values=custom_columns,
                    )
                )
            else:
                input = json_obj.get(input_key_name)
                actual_output = json_obj.get(actual_output_key_name)
                expected_output = json_obj.get(expected_output_key_name)
                context = json_obj.get(context_key_name)
                retrieval_context = reconstruct_retrieval_context(
                    json_obj.get(retrieval_context_key_name)
                )
                tools_called = json_obj.get(tools_called_key_name)
                expected_tools = json_obj.get(expected_tools_key_name)
                token_cost = json_obj.get(token_cost_key_name)
                input_token_count = json_obj.get(input_token_count_key_name)
                output_token_count = json_obj.get(output_token_count_key_name)
                comments = json_obj.get(comments_key_name)
                name = json_obj.get(name_key_name)
                source_file = json_obj.get(source_file_key_name)
                metadata = json_obj.get(additional_metadata_key_name)
                custom_columns = json_obj.get(custom_column_key_values_key_name)

                self.add_golden(
                    Golden(
                        expectations=json_obj.get("expectations"),
                        input=input,
                        actual_output=actual_output,
                        expected_output=expected_output,
                        context=context,
                        retrieval_context=retrieval_context,
                        tools_called=tools_called,
                        expected_tools=expected_tools,
                        token_cost=token_cost,
                        input_token_count=input_token_count,
                        output_token_count=output_token_count,
                        additional_metadata=metadata,
                        custom_column_key_values=custom_columns,
                        comments=comments,
                        name=name,
                        source_file=source_file,
                    )
                )

    def add_goldens_from_jsonl_file(
        self,
        file_path: str,
        input_key_name: str = "input",
        actual_output_key_name: Optional[str] = "actual_output",
        expected_output_key_name: Optional[str] = "expected_output",
        context_key_name: Optional[str] = "context",
        context_col_delimiter: str = DELIMITER,
        retrieval_context_key_name: Optional[str] = "retrieval_context",
        retrieval_context_col_delimiter: str = DELIMITER,
        tools_called_key_name: Optional[str] = "tools_called",
        expected_tools_key_name: Optional[str] = "expected_tools",
        token_cost_key_name: Optional[str] = "token_cost",
        input_token_count_key_name: Optional[str] = "input_token_count",
        output_token_count_key_name: Optional[str] = "output_token_count",
        comments_key_name: str = "comments",
        name_key_name: str = "name",
        source_file_key_name: Optional[str] = "source_file",
        additional_metadata_key_name: Optional[str] = "additional_metadata",
        custom_column_key_values_key_name: Optional[
            str
        ] = "custom_column_key_values",
        scenario_key_name: Optional[str] = "scenario",
        turns_key_name: Optional[str] = "turns",
        expected_outcome_key_name: Optional[str] = "expected_outcome",
        user_description_key_name: Optional[str] = "user_description",
        persona_key_name: Optional[str] = "persona",
        encoding_type: str = "utf-8",
    ):
        def parse_context(value, delimiter: str):
            if value is None:
                return None
            if isinstance(value, list):
                return value
            if isinstance(value, str):
                return value.split(delimiter) if value else []
            raise TypeError(
                "Expected context fields in JSONL goldens to be a list, string, or null."
            )

        def parse_tools(value):
            if value is None or value == "":
                return None
            if isinstance(value, str):
                value = trimAndLoadJson(value)
            return [ToolCall(**tool) for tool in value]

        try:
            with open(file_path, "r", encoding=encoding_type) as file:
                json_lines = [
                    (line_number, line.strip())
                    for line_number, line in enumerate(file, start=1)
                    if line.strip()
                ]
        except FileNotFoundError:
            raise FileNotFoundError(f"The file {file_path} was not found.")

        for line_number, line in json_lines:
            try:
                json_obj = json.loads(line)
            except json.JSONDecodeError:
                raise ValueError(
                    f"The file {file_path} contains invalid JSON on line {line_number}."
                )

            if scenario_key_name in json_obj and json_obj[scenario_key_name]:
                scenario = json_obj.get(scenario_key_name)
                turns = json_obj.get(turns_key_name, [])
                expected_outcome = json_obj.get(expected_outcome_key_name)
                user_description = json_obj.get(user_description_key_name)
                context = parse_context(
                    json_obj.get(context_key_name), context_col_delimiter
                )
                comments = json_obj.get(comments_key_name)
                name = json_obj.get(name_key_name)
                parsed_turns = parse_turns(turns) if turns else []
                metadata = json_obj.get(additional_metadata_key_name)
                custom_column_key_values = json_obj.get(
                    custom_column_key_values_key_name
                )

                self.add_golden(
                    ConversationalGolden(
                        expectations=json_obj.get("expectations"),
                        scenario=scenario,
                        turns=parsed_turns,
                        expected_outcome=expected_outcome,
                        expected_tools=json_obj.get(expected_tools_key_name),
                        **persona_kwargs(
                            json_obj.get(persona_key_name), user_description
                        ),
                        context=context,
                        comments=comments,
                        name=name,
                        additional_metadata=metadata,
                        custom_column_key_values=custom_column_key_values,
                    )
                )
            else:
                input = json_obj.get(input_key_name)
                actual_output = json_obj.get(actual_output_key_name)
                expected_output = json_obj.get(expected_output_key_name)
                context = parse_context(
                    json_obj.get(context_key_name), context_col_delimiter
                )
                retrieval_context = reconstruct_retrieval_context(
                    parse_context(
                        json_obj.get(retrieval_context_key_name),
                        retrieval_context_col_delimiter,
                    )
                )
                tools_called = parse_tools(json_obj.get(tools_called_key_name))
                expected_tools = parse_tools(
                    json_obj.get(expected_tools_key_name)
                )
                token_cost = json_obj.get(token_cost_key_name)
                input_token_count = json_obj.get(input_token_count_key_name)
                output_token_count = json_obj.get(output_token_count_key_name)
                comments = json_obj.get(comments_key_name)
                name = json_obj.get(name_key_name)
                source_file = json_obj.get(source_file_key_name)
                metadata = json_obj.get(additional_metadata_key_name)
                custom_column_key_values = json_obj.get(
                    custom_column_key_values_key_name
                )

                self.add_golden(
                    Golden(
                        expectations=json_obj.get("expectations"),
                        input=input,
                        actual_output=actual_output,
                        expected_output=expected_output,
                        context=context,
                        retrieval_context=retrieval_context,
                        tools_called=tools_called,
                        expected_tools=expected_tools,
                        token_cost=token_cost,
                        input_token_count=input_token_count,
                        output_token_count=output_token_count,
                        additional_metadata=metadata,
                        custom_column_key_values=custom_column_key_values,
                        comments=comments,
                        name=name,
                        source_file=source_file,
                    )
                )

    def push(
        self,
        alias: str,
        finalized: bool = True,
        version: Optional[str] = None,
    ):
        if len(self.goldens) == 0:
            raise ValueError(
                "Unable to push empty dataset to Confident AI, there must be at least one golden in dataset."
            )

        api = Api(api_key=self.confident_api_key)
        api_dataset = APIDataset(
            goldens=self.goldens if not self._multi_turn else None,
            conversationalGoldens=(self.goldens if self._multi_turn else None),
            finalized=finalized,
            version=version,
        )
        try:
            body = api_dataset.model_dump(by_alias=True, exclude_none=True)
        except AttributeError:
            # Pydantic version below 2.0
            body = api_dataset.dict(by_alias=True, exclude_none=True)

        strip_local_golden_fields(
            body.get("goldens") or body.get("conversationalGoldens") or []
        )

        _, link = api.send_request(
            method=HttpMethods.POST,
            endpoint=Endpoints.DATASET_ALIAS_ENDPOINT,
            body=body,
            url_params={"alias": alias},
        )
        if link:
            console = Console()
            console.print(
                "✅ Dataset successfully pushed to Confident AI! View at "
                f"[link={link}]{link}[/link]"
            )
            open_browser(link)

    def pull(
        self,
        alias: str,
        finalized: bool = True,
        auto_convert_goldens_to_test_cases: bool = False,
        public: bool = False,
        version: Optional[str] = None,
    ):
        api = Api(api_key=self.confident_api_key)
        with Progress(
            SpinnerColumn(style="rgb(106,0,255)"),
            BarColumn(bar_width=60),
            TextColumn("[progress.description]{task.description}"),
            transient=False,
        ) as progress:
            task_id = progress.add_task(
                f"Pulling [rgb(106,0,255)]'{alias}'[/rgb(106,0,255)] from Confident AI...",
                total=100,
            )
            start_time = time.perf_counter()
            params = {
                "finalized": str(finalized).lower(),
                "public": str(public).lower(),
            }
            if version is not None:
                params["version"] = version
            data, _ = api.send_request(
                method=HttpMethods.GET,
                endpoint=Endpoints.DATASET_ALIAS_ENDPOINT,
                url_params={"alias": alias},
                params=params,
            )

            response = DatasetHttpResponse(
                id=data["id"],
                version=data.get("version"),
                goldens=convert_keys_to_snake_case(data.get("goldens", None)),
                conversationalGoldens=convert_keys_to_snake_case(
                    data.get("conversationalGoldens", None)
                ),
            )

            self._alias = alias
            self._id = response.id
            self._version = response.version
            self._multi_turn = response.goldens is None
            self.goldens = []
            self.test_cases = []

            if auto_convert_goldens_to_test_cases:
                if not self._multi_turn:
                    llm_test_cases = convert_goldens_to_test_cases(
                        response.goldens, alias, response.id, response.version
                    )
                    self._llm_test_cases.extend(llm_test_cases)
                else:
                    conversational_test_cases = (
                        convert_convo_goldens_to_convo_test_cases(
                            response.conversational_goldens,
                            alias,
                            response.id,
                            response.version,
                        )
                    )
                    self._conversational_test_cases.extend(
                        conversational_test_cases
                    )
            else:
                if not self._multi_turn:
                    self.goldens = response.goldens
                else:
                    self.goldens = response.conversational_goldens

                for golden in self.goldens:
                    golden._dataset_alias = alias
                    golden._dataset_id = response.id
                    golden._dataset_version = response.version

            end_time = time.perf_counter()
            time_taken = format(end_time - start_time, ".2f")
            progress.update(
                task_id,
                description=f"{progress.tasks[task_id].description} [rgb(25,227,160)]Done! ({time_taken}s)",
                completed=100,
            )

    def create_version(
        self, alias: str, _verbose: Optional[bool] = True
    ) -> str:
        api = Api(api_key=self.confident_api_key)
        dataset_id = (
            self._id
            if alias == self._alias and self._id is not None
            else resolve_id_by_alias(
                api, Endpoints.DATASETS_ENDPOINT, "datasets", alias, "dataset"
            )
        )
        data, _ = api.send_request(
            method=HttpMethods.POST,
            endpoint=Endpoints.DATASET_ALIAS_VERSIONS_ENDPOINT,
            url_params={"alias": alias},
            body={},
        )
        response = CreateDatasetVersionHttpResponse(**data)
        self._alias = alias
        self._id = dataset_id
        self._version = response.version
        if _verbose:
            console = Console()
            console.print(
                f"✅ New Dataset version successfully created: {response.version}"
            )
        return response.version

    def get_versions(self, alias: str) -> List[DatasetVersion]:
        api = Api(api_key=self.confident_api_key)
        data, _ = api.send_request(
            method=HttpMethods.GET,
            endpoint=Endpoints.DATASET_ALIAS_VERSIONS_ENDPOINT,
            url_params={"alias": alias},
        )
        response = DatasetVersionsHttpResponse(**data)
        return response.versions

    def queue(
        self,
        alias: str,
        goldens: Union[List[Golden], List[ConversationalGolden]],
        print_response: bool = True,
    ):
        if len(goldens) == 0:
            raise ValueError(
                f"Can't queue empty list of goldens to dataset with alias: {alias} on Confident AI."
            )
        api = Api(api_key=self.confident_api_key)

        multi_turn = isinstance(goldens[0], ConversationalGolden)

        api_dataset = APIQueueDataset(
            alias=alias,
            goldens=goldens if not multi_turn else None,
            conversationalGoldens=goldens if multi_turn else None,
        )
        try:
            body = api_dataset.model_dump(by_alias=True, exclude_none=True)
        except AttributeError:
            # Pydantic version below 2.0
            body = api_dataset.dict(by_alias=True, exclude_none=True)
        strip_local_golden_fields(
            body.get("goldens") or body.get("conversationalGoldens") or []
        )

        _, link = api.send_request(
            method=HttpMethods.POST,
            endpoint=Endpoints.DATASET_ALIAS_QUEUE_ENDPOINT,
            body=body,
            url_params={"alias": alias},
        )
        if link and print_response:
            console = Console()
            console.print(
                "✅ Goldens successfully queued to Confident AI! Annotate & finalized them at "
                f"[link={link}]{link}[/link]"
            )

    def delete(
        self,
        alias: str,
    ):
        api = Api(api_key=self.confident_api_key)
        api.send_request(
            method=HttpMethods.DELETE,
            endpoint=Endpoints.DATASET_ALIAS_ENDPOINT,
            url_params={"alias": alias},
        )
        console = Console()
        console.print("✅ Dataset successfully deleted from Confident AI!")

    def update_golden(
        self,
        golden: Union[Golden, ConversationalGolden],
        finalized: bool = True,
        alias: Optional[str] = None,
    ):
        dataset_alias = alias if alias is not None else self._alias
        if not golden.id or not dataset_alias:
            raise ValueError(
                "Cannot update a golden without an id and alias. Pull the dataset first "
                "so it carries alias and golden ids assigned by Confident AI, or pass "
                "the alias and golden id directly."
            )
        api = Api(api_key=self.confident_api_key)
        api.send_request(
            method=HttpMethods.PUT,
            endpoint=Endpoints.GOLDEN_ENDPOINT,
            body=serialize_golden_for_api(golden, finalized),
            url_params={"goldenId": golden.id, "alias": dataset_alias},
        )
        console = Console()
        console.print("✅ Golden successfully updated on Confident AI!")

    def delete_golden(
        self,
        golden: Union[Golden, ConversationalGolden, str],
        alias: Optional[str] = None,
    ):
        golden_id = golden if isinstance(golden, str) else golden.id
        dataset_alias = alias if alias is not None else self._alias
        if not golden_id or not dataset_alias:
            raise ValueError(
                "Cannot delete a golden without an id and alias. Pull the dataset first "
                "so it carries alias and golden ids assigned by Confident AI, or pass "
                "the alias and golden id directly."
            )
        api = Api(api_key=self.confident_api_key)
        api.send_request(
            method=HttpMethods.DELETE,
            endpoint=Endpoints.GOLDEN_ENDPOINT,
            url_params={"goldenId": golden_id, "alias": dataset_alias},
        )
        console = Console()
        console.print("✅ Golden successfully deleted from Confident AI!")

    @classmethod
    def list(
        cls, confident_api_key: Optional[str] = None
    ) -> List[DatasetSummary]:
        api = Api(api_key=confident_api_key)
        data, _ = api.send_request(
            method=HttpMethods.GET,
            endpoint=Endpoints.V2_DATASETS_ENDPOINT,
        )
        return [DatasetSummary(**dataset) for dataset in data["datasets"]]

    def get_golden(
        self,
        golden_id: str,
        alias: Optional[str] = None,
        dataset_id: Optional[str] = None,
    ) -> Union[Golden, ConversationalGolden]:
        api = Api(api_key=self.confident_api_key)
        dataset_alias, resolved_dataset_id = self._resolve_dataset(
            api, alias, dataset_id
        )
        data, _ = api.send_request(
            method=HttpMethods.GET,
            endpoint=Endpoints.V2_DATASET_GOLDEN_ENDPOINT,
            url_params={
                "datasetId": resolved_dataset_id,
                "goldenId": golden_id,
            },
        )
        golden_data = convert_keys_to_snake_case(data)
        golden = (
            ConversationalGolden(**golden_data)
            if "scenario" in golden_data
            else Golden(**golden_data)
        )
        golden._dataset_alias = dataset_alias
        golden._dataset_id = resolved_dataset_id
        return golden

    def push_golden(
        self,
        golden: Union[Golden, ConversationalGolden],
        finalized: bool = True,
        version: Optional[str] = None,
        alias: Optional[str] = None,
        dataset_id: Optional[str] = None,
    ) -> str:
        api = Api(api_key=self.confident_api_key)
        _, resolved_dataset_id = self._resolve_dataset(api, alias, dataset_id)
        body = {"golden": serialize_golden_for_api(golden, finalized)}
        if version is not None:
            body["version"] = version
        data, link = api.send_request(
            method=HttpMethods.POST,
            endpoint=Endpoints.V2_DATASET_GOLDENS_ENDPOINT,
            url_params={"datasetId": resolved_dataset_id},
            body=body,
        )
        golden.id = data["id"]
        print_success("Golden successfully pushed!", link)
        return golden.id

    def list_ingestion_tasks(
        self,
        data_model: Optional[IngestionDataModel] = None,
        alias: Optional[str] = None,
        dataset_id: Optional[str] = None,
    ) -> List[IngestionTaskSummary]:
        api = Api(api_key=self.confident_api_key)
        _, resolved_dataset_id = self._resolve_dataset(api, alias, dataset_id)
        params = (
            {"dataModel": IngestionDataModel(data_model).value}
            if data_model is not None
            else None
        )
        data, _ = api.send_request(
            method=HttpMethods.GET,
            endpoint=Endpoints.V2_DATASET_INGESTION_TASKS_ENDPOINT,
            url_params={"datasetId": resolved_dataset_id},
            params=params,
        )
        return [
            IngestionTaskSummary(**task)
            for task in data["datasetIngestionTasks"]
        ]

    def create_ingestion_task(
        self,
        name: str,
        data_model: IngestionDataModel,
        *,
        description: Optional[str] = None,
        enabled: Optional[bool] = None,
        sample_rate: Optional[float] = None,
        filters: Optional[Union[FilterSet, Dict[str, Any]]] = None,
        span_type: Optional[str] = None,
        max_goldens: Optional[int] = None,
        include: Optional[List[GoldenField]] = None,
        golden_config: Optional[GoldenConfig] = None,
        transformer_config: Optional[TransformerConfig] = None,
        assignment_config: Optional[AssignmentConfig] = None,
        alias: Optional[str] = None,
        dataset_id: Optional[str] = None,
    ) -> str:
        api = Api(api_key=self.confident_api_key)
        _, resolved_dataset_id = self._resolve_dataset(api, alias, dataset_id)
        body = request_body(
            name=name,
            data_model=data_model,
            description=description,
            enabled=enabled,
            sample_rate=sample_rate,
            filters=filters,
            span_type=span_type,
            max_goldens=max_goldens,
            **golden_field_flags(include),
            **config_fields(golden_config),
            **config_fields(transformer_config),
            **config_fields(assignment_config),
        )
        data, link = api.send_request(
            method=HttpMethods.POST,
            endpoint=Endpoints.V2_DATASET_INGESTION_TASKS_ENDPOINT,
            url_params={"datasetId": resolved_dataset_id},
            body=body,
        )
        print_success("Ingestion task successfully created!", link)
        return data["id"]

    def get_ingestion_task(
        self,
        task_id: str,
        alias: Optional[str] = None,
        dataset_id: Optional[str] = None,
    ) -> DatasetIngestionTask:
        api = Api(api_key=self.confident_api_key)
        _, resolved_dataset_id = self._resolve_dataset(api, alias, dataset_id)
        data, _ = api.send_request(
            method=HttpMethods.GET,
            endpoint=Endpoints.V2_DATASET_INGESTION_TASK_ENDPOINT,
            url_params={
                "datasetId": resolved_dataset_id,
                "datasetIngestionTaskId": task_id,
            },
        )
        return DatasetIngestionTask(**data)

    def update_ingestion_task(
        self,
        task_id: str,
        *,
        name: Optional[str] = UNSET,
        data_model: Optional[IngestionDataModel] = UNSET,
        description: Optional[str] = UNSET,
        enabled: Optional[bool] = UNSET,
        sample_rate: Optional[float] = UNSET,
        filters: Optional[Union[FilterSet, Dict[str, Any]]] = UNSET,
        span_type: Optional[str] = UNSET,
        max_goldens: Optional[int] = UNSET,
        include: Optional[List[GoldenField]] = UNSET,
        golden_config: Optional[GoldenConfig] = UNSET,
        transformer_config: Optional[TransformerConfig] = UNSET,
        assignment_config: Optional[AssignmentConfig] = UNSET,
        alias: Optional[str] = None,
        dataset_id: Optional[str] = None,
    ) -> DatasetIngestionTask:
        api = Api(api_key=self.confident_api_key)
        _, resolved_dataset_id = self._resolve_dataset(api, alias, dataset_id)
        body = request_body(
            name=name,
            data_model=data_model,
            description=clearable(description),
            enabled=enabled,
            sample_rate=sample_rate,
            filters=filters,
            span_type=clearable(span_type),
            max_goldens=clearable(max_goldens),
            **golden_field_flags(include),
            **config_fields(golden_config),
            **config_fields(transformer_config),
            **config_fields(assignment_config),
        )
        data, link = api.send_request(
            method=HttpMethods.PUT,
            endpoint=Endpoints.V2_DATASET_INGESTION_TASK_ENDPOINT,
            url_params={
                "datasetId": resolved_dataset_id,
                "datasetIngestionTaskId": task_id,
            },
            body=body,
        )
        print_success("Ingestion task successfully updated!", link)
        return DatasetIngestionTask(**data)

    def delete_ingestion_task(
        self,
        task_id: str,
        alias: Optional[str] = None,
        dataset_id: Optional[str] = None,
    ) -> None:
        api = Api(api_key=self.confident_api_key)
        _, resolved_dataset_id = self._resolve_dataset(api, alias, dataset_id)
        api.send_request(
            method=HttpMethods.DELETE,
            endpoint=Endpoints.V2_DATASET_INGESTION_TASK_ENDPOINT,
            url_params={
                "datasetId": resolved_dataset_id,
                "datasetIngestionTaskId": task_id,
            },
        )
        print_success("Ingestion task successfully deleted!")

    def run_evaluation(
        self,
        evaluator_collection: Optional[str] = None,
        *,
        trace_evaluator_collection: Optional[str] = None,
        identifier: Optional[str] = None,
        version: Optional[str] = None,
        ai_connection_id: Optional[str] = None,
        voice_connection_id: Optional[str] = None,
        prompt_alias: Optional[str] = None,
        prompt_commit: Optional[str] = None,
        variables_mapping: Optional[Dict[str, str]] = None,
        include_simulation: Optional[bool] = None,
        generation_config: Optional[GenerationConfig] = None,
        mcp_server_ids: Optional[List[str]] = None,
        alias: Optional[str] = None,
        dataset_id: Optional[str] = None,
    ) -> DatasetEvaluationRun:
        api = Api(api_key=self.confident_api_key)
        _, resolved_dataset_id = self._resolve_dataset(api, alias, dataset_id)
        body = request_body(
            evaluator_collection=evaluator_collection,
            trace_evaluator_collection=trace_evaluator_collection,
            identifier=identifier,
            version=version,
            ai_connection_id=ai_connection_id,
            voice_connection_id=voice_connection_id,
            prompt_alias=prompt_alias,
            prompt_commit=prompt_commit,
            variables_mapping=variables_mapping,
            include_simulation=include_simulation,
            **config_fields(generation_config),
            mcp_server_ids=mcp_server_ids,
        )
        data, link = api.send_request(
            method=HttpMethods.POST,
            endpoint=Endpoints.V2_DATASET_RUN_ENDPOINT,
            url_params={"datasetId": resolved_dataset_id},
            body=body,
        )
        run = DatasetEvaluationRun(**data)
        print_success(
            f"Evaluation of {run.test_case_count} test cases successfully started!",
            link,
        )
        return run

    def _resolve_dataset(
        self,
        api: Api,
        alias: Optional[str],
        dataset_id: Optional[str],
    ) -> Tuple[Optional[str], str]:
        if alias is not None and dataset_id is not None:
            raise ValueError("Pass either alias or dataset_id, not both.")
        if dataset_id is not None:
            return None, dataset_id
        dataset_alias = alias if alias is not None else self._alias
        if dataset_alias is None:
            raise ValueError(
                "Pass the dataset's alias or dataset_id, or pull the dataset first."
            )
        return dataset_alias, resolve_id_by_alias(
            api,
            Endpoints.V2_DATASETS_ENDPOINT,
            "datasets",
            dataset_alias,
            "dataset",
        )

    def generate_goldens_from_docs(
        self,
        document_paths: List[str],
        include_expected_output: bool = True,
        max_goldens_per_context: int = 2,
        context_construction_config=None,
        synthesizer=None,
    ):
        from deepeval.synthesizer import Synthesizer
        from deepeval.synthesizer.config import ContextConstructionConfig

        if synthesizer is None:
            synthesizer = Synthesizer()
        else:
            assert isinstance(synthesizer, Synthesizer)

        if context_construction_config is not None:
            assert isinstance(
                context_construction_config, ContextConstructionConfig
            )

        self.goldens.extend(
            synthesizer.generate_goldens_from_docs(
                document_paths=document_paths,
                include_expected_output=include_expected_output,
                max_goldens_per_context=max_goldens_per_context,
                context_construction_config=context_construction_config,
                _send_data=False,
            )
        )

    def generate_goldens_from_contexts(
        self,
        contexts: List[List[str]],
        include_expected_output: bool = True,
        max_goldens_per_context: int = 2,
        synthesizer=None,
    ):
        from deepeval.synthesizer import Synthesizer

        if synthesizer is None:
            synthesizer = Synthesizer()
        else:
            assert isinstance(synthesizer, Synthesizer)

        self.goldens.extend(
            synthesizer.generate_goldens_from_contexts(
                contexts=contexts,
                include_expected_output=include_expected_output,
                max_goldens_per_context=max_goldens_per_context,
                _send_data=False,
            )
        )

    def generate_goldens_from_scratch(
        self,
        num_goldens: int,
        synthesizer=None,
    ):
        from deepeval.synthesizer import Synthesizer

        if synthesizer is None:
            synthesizer = Synthesizer()
        else:
            assert isinstance(synthesizer, Synthesizer)

        self.goldens.extend(
            synthesizer.generate_goldens_from_scratch(
                num_goldens=num_goldens,
                _send_data=False,
            )
        )

    def save_as(
        self,
        file_type: Literal["json", "csv", "jsonl"],
        directory: str,
        file_name: Optional[str] = None,
        include_test_cases: bool = False,
    ) -> str:
        if file_type not in valid_file_types:
            raise ValueError(
                f"Invalid file type. Available file types to save as: {', '.join(type for type in valid_file_types)}"
            )

        if self._multi_turn:
            goldens = [
                ConversationalGolden(
                    scenario=golden.scenario,
                    turns=golden.turns,
                    expected_outcome=golden.expected_outcome,
                    expected_tools=golden.expected_tools,
                    persona=golden.persona,
                    context=golden.context,
                    name=golden.name,
                    comments=golden.comments,
                    additional_metadata=golden.additional_metadata,
                    custom_column_key_values=golden.custom_column_key_values,
                    expectations=golden.expectations,
                )
                for golden in self.goldens
            ]
        else:
            goldens = [
                Golden(
                    input=golden.input,
                    expected_output=golden.expected_output,
                    actual_output=golden.actual_output,
                    retrieval_context=golden.retrieval_context,
                    context=golden.context,
                    name=golden.name,
                    comments=golden.comments,
                    source_file=golden.source_file,
                    tools_called=golden.tools_called,
                    expected_tools=golden.expected_tools,
                    additional_metadata=golden.additional_metadata,
                    custom_column_key_values=golden.custom_column_key_values,
                    expectations=golden.expectations,
                )
                for golden in self.goldens
            ]
        if include_test_cases:
            if self._multi_turn:
                goldens.extend(
                    convert_convo_test_cases_to_convo_goldens(self.test_cases)
                )
            else:
                goldens.extend(convert_test_cases_to_goldens(self.test_cases))

        if len(goldens) == 0:
            raise ValueError(
                f"No goldens found. Please generate goldens before attempting to save data as {file_type}"
            )

        new_filename = (
            datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            if file_name is None
            else file_name
        ) + f".{file_type}"

        if not os.path.exists(directory):
            os.makedirs(directory)

        full_file_path = os.path.join(directory, new_filename)

        if file_type == "json":
            with _open_export_file(full_file_path) as file:
                if self._multi_turn:
                    json_data = []
                    for golden in goldens:
                        # Serialize turns as structured list of dicts
                        turns_list = (
                            json.loads(format_turns(golden.turns))
                            if golden.turns
                            else None
                        )
                        json_data.append(
                            {
                                "scenario": golden.scenario,
                                "turns": turns_list,
                                "expected_outcome": golden.expected_outcome,
                                "expected_tools": _dump_expected_tools(golden),
                                "user_description": golden.user_description,
                                "persona": serialize_persona(golden.persona),
                                "context": golden.context,
                                "name": golden.name,
                                "comments": golden.comments,
                                "additional_metadata": golden.additional_metadata,
                                "custom_column_key_values": golden.custom_column_key_values,
                                "expectations": (
                                    golden.expectations.model_dump()
                                    if golden.expectations is not None
                                    else None
                                ),
                            }
                        )
                else:
                    json_data = []
                    for golden in goldens:
                        # Convert ToolCall lists to list[dict]
                        def _dump_tools(tools):
                            if tools is None:
                                return None
                            dumped = []
                            for t in tools:
                                if hasattr(t, "model_dump"):
                                    dumped.append(
                                        t.model_dump(
                                            by_alias=True,
                                            exclude_none=True,
                                            mode="json",
                                        )
                                    )
                                elif hasattr(t, "dict"):
                                    dumped.append(t.dict(exclude_none=True))
                                else:
                                    dumped.append(t)
                            return dumped

                        json_data.append(
                            {
                                "input": golden.input,
                                "actual_output": golden.actual_output,
                                "expected_output": golden.expected_output,
                                "retrieval_context": serialize_retrieval_context(
                                    golden.retrieval_context
                                ),
                                "context": golden.context,
                                "name": golden.name,
                                "comments": golden.comments,
                                "source_file": golden.source_file,
                                "tools_called": _dump_tools(
                                    golden.tools_called
                                ),
                                "expected_tools": _dump_tools(
                                    golden.expected_tools
                                ),
                                "token_cost": golden.token_cost,
                                "input_token_count": golden.input_token_count,
                                "output_token_count": golden.output_token_count,
                                "additional_metadata": golden.additional_metadata,
                                "custom_column_key_values": golden.custom_column_key_values,
                                "expectations": (
                                    golden.expectations.model_dump()
                                    if golden.expectations is not None
                                    else None
                                ),
                            }
                        )
                json.dump(json_data, file, indent=4, ensure_ascii=False)
        elif file_type == "csv":
            with _open_export_file(full_file_path, newline="") as file:
                writer = csv.writer(file)
                if self._multi_turn:
                    writer.writerow(
                        [
                            "scenario",
                            "turns",
                            "expected_outcome",
                            "user_description",
                            "context",
                            "name",
                            "comments",
                            "additional_metadata",
                            "custom_column_key_values",
                            "expectations",
                            "expected_tools",
                        ]
                    )
                    for golden in goldens:
                        context = join_context(golden.context)
                        turns = (
                            format_turns(golden.turns)
                            if golden.turns is not None
                            else None
                        )
                        additional_metadata = (
                            json.dumps(
                                golden.additional_metadata, ensure_ascii=False
                            )
                            if golden.additional_metadata is not None
                            else None
                        )
                        custom_cols = (
                            json.dumps(
                                golden.custom_column_key_values,
                                ensure_ascii=False,
                            )
                            if golden.custom_column_key_values
                            else None
                        )
                        writer.writerow(
                            [
                                golden.scenario,
                                turns,
                                golden.expected_outcome,
                                golden.user_description,
                                context,
                                golden.name,
                                golden.comments,
                                additional_metadata,
                                custom_cols,
                                (
                                    golden.expectations.model_dump_json()
                                    if golden.expectations is not None
                                    else None
                                ),
                                (
                                    json.dumps(_dump_expected_tools(golden))
                                    if golden.expected_tools is not None
                                    else None
                                ),
                            ]
                        )
                else:
                    writer.writerow(
                        [
                            "input",
                            "actual_output",
                            "expected_output",
                            "retrieval_context",
                            "context",
                            "name",
                            "comments",
                            "source_file",
                            "tools_called",
                            "expected_tools",
                            "token_cost",
                            "input_token_count",
                            "output_token_count",
                            "additional_metadata",
                            "custom_column_key_values",
                            "expectations",
                        ]
                    )
                    for golden in goldens:
                        retrieval_context = join_retrieval_context(
                            golden.retrieval_context
                        )
                        context = join_context(golden.context)

                        # Dump tools as JSON strings for CSV
                        def _dump_tools_csv(tools):
                            if not tools:
                                return None
                            dumped = []
                            for t in tools:
                                if hasattr(t, "model_dump"):
                                    dumped.append(
                                        t.model_dump(
                                            by_alias=True,
                                            exclude_none=True,
                                            mode="json",
                                        )
                                    )
                                elif hasattr(t, "dict"):
                                    dumped.append(t.dict(exclude_none=True))
                                else:
                                    dumped.append(t)
                            return json.dumps(dumped, ensure_ascii=False)

                        tools_called = _dump_tools_csv(golden.tools_called)
                        expected_tools = _dump_tools_csv(golden.expected_tools)
                        additional_metadata = (
                            json.dumps(
                                golden.additional_metadata, ensure_ascii=False
                            )
                            if golden.additional_metadata is not None
                            else None
                        )
                        custom_cols = (
                            json.dumps(
                                golden.custom_column_key_values,
                                ensure_ascii=False,
                            )
                            if golden.custom_column_key_values
                            else None
                        )
                        writer.writerow(
                            [
                                golden.input,
                                golden.actual_output,
                                golden.expected_output,
                                retrieval_context,
                                context,
                                golden.name,
                                golden.comments,
                                golden.source_file,
                                tools_called,
                                expected_tools,
                                golden.token_cost,
                                golden.input_token_count,
                                golden.output_token_count,
                                additional_metadata,
                                custom_cols,
                                (
                                    golden.expectations.model_dump_json()
                                    if golden.expectations is not None
                                    else None
                                ),
                            ]
                        )
        elif file_type == "jsonl":
            with _open_export_file(full_file_path) as file:
                for golden in goldens:
                    if self._multi_turn:
                        turns = (
                            json.loads(format_turns(golden.turns))
                            if golden.turns
                            else None
                        )
                        record = {
                            "scenario": golden.scenario,
                            "turns": turns,
                            "expected_outcome": golden.expected_outcome,
                            "expected_tools": _dump_expected_tools(golden),
                            "user_description": golden.user_description,
                            "persona": serialize_persona(golden.persona),
                            "context": golden.context,
                            "name": golden.name,
                            "comments": golden.comments,
                            "additional_metadata": golden.additional_metadata,
                            "custom_column_key_values": golden.custom_column_key_values,
                            "expectations": (
                                golden.expectations.model_dump()
                                if golden.expectations is not None
                                else None
                            ),
                        }
                    else:
                        retrieval_context = join_retrieval_context(
                            golden.retrieval_context
                        )
                        context = join_context(golden.context)

                        # Convert ToolCall lists to list[dict]
                        def _dump_tools(tools):
                            if tools is None:
                                return None
                            dumped = []
                            for t in tools:
                                if hasattr(t, "model_dump"):
                                    dumped.append(
                                        t.model_dump(
                                            by_alias=True,
                                            exclude_none=True,
                                            mode="json",
                                        )
                                    )
                                elif hasattr(t, "dict"):
                                    dumped.append(t.dict(exclude_none=True))
                                else:
                                    dumped.append(t)
                            return dumped

                        record = {
                            "input": golden.input,
                            "actual_output": golden.actual_output,
                            "expected_output": golden.expected_output,
                            "retrieval_context": retrieval_context,
                            "context": context,
                            "name": golden.name,
                            "comments": golden.comments,
                            "source_file": golden.source_file,
                            "tools_called": _dump_tools(golden.tools_called),
                            "expected_tools": _dump_tools(
                                golden.expected_tools
                            ),
                            "token_cost": golden.token_cost,
                            "input_token_count": golden.input_token_count,
                            "output_token_count": golden.output_token_count,
                            "additional_metadata": golden.additional_metadata,
                            "custom_column_key_values": golden.custom_column_key_values,
                            "expectations": (
                                golden.expectations.model_dump()
                                if golden.expectations is not None
                                else None
                            ),
                        }

                    file.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"Evaluation dataset saved at {full_file_path}!")
        return full_file_path

    def evals_iterator(
        self,
        metrics: Optional[List[BaseMetric]] = None,
        hyperparameters: Optional[
            Dict[str, Union[str, int, float, Prompt]]
        ] = None,
        identifier: Optional[str] = None,
        display_config: Optional["DisplayConfig"] = None,
        cache_config: Optional["CacheConfig"] = None,
        error_config: Optional["ErrorConfig"] = None,
        async_config: Optional["AsyncConfig"] = None,
    ) -> Iterator[Golden]:
        from deepeval.evaluate.utils import (
            aggregate_metric_pass_rates,
            print_test_result,
            write_test_result_to_file,
        )
        from deepeval.evaluate.types import EvaluationResult, TestResult
        from deepeval.evaluate.execute import (
            a_execute_agentic_test_cases_from_loop,
            execute_agentic_test_cases_from_loop,
        )
        from deepeval.evaluate.configs import (
            AsyncConfig,
            DisplayConfig,
            CacheConfig,
            ErrorConfig,
        )

        if display_config is None:
            display_config: DisplayConfig = DisplayConfig()
        if cache_config is None:
            cache_config: CacheConfig = CacheConfig()
        if error_config is None:
            error_config: ErrorConfig = ErrorConfig()
        if async_config is None:
            async_config: AsyncConfig = AsyncConfig()

        if not self.goldens or len(self.goldens) == 0:
            raise ValueError("Unable to evaluate dataset with no goldens.")
        goldens = self.goldens
        with capture_evaluation_run(Entrypoint.EVALS_ITERATOR):
            # Under `deepeval test run` the CLI owns the run, as it does for
            # `evaluate()`: resetting here would cancel its live stream, so
            # these goldens join its run and the CLI wraps it up.
            running_deepeval = get_is_running_deepeval()
            if not running_deepeval:
                global_test_run_manager.reset()
            owns_stream = (
                not running_deepeval
                and global_test_run_manager.start_stream(identifier=identifier)
            )
            start_time = time.perf_counter()
            test_results: List[TestResult] = []

            try:
                if async_config.run_async:
                    loop = get_or_create_event_loop()
                    for golden in a_execute_agentic_test_cases_from_loop(
                        goldens=goldens,
                        identifier=identifier,
                        loop=loop,
                        trace_metrics=metrics,
                        test_results=test_results,
                        display_config=display_config,
                        cache_config=cache_config,
                        error_config=error_config,
                        async_config=async_config,
                    ):
                        yield golden

                else:
                    for golden in execute_agentic_test_cases_from_loop(
                        goldens=goldens,
                        trace_metrics=metrics,
                        display_config=display_config,
                        cache_config=cache_config,
                        error_config=error_config,
                        test_results=test_results,
                        identifier=identifier,
                    ):
                        yield golden
            except BaseException as error:
                # Ctrl+C, an error, or the caller leaving the loop early
                # stopped the run: end it on Confident AI with what it has.
                # Anything the caller's loop body raises reaches this
                # generator as GeneratorExit, so it ends the run as cancelled.
                if owns_stream:
                    global_test_run_manager.end_interrupted_stream(error)
                raise

            end_time = time.perf_counter()
            run_duration = end_time - start_time
            render_and_export_report(test_results, display_config, identifier)

            test_run = global_test_run_manager.get_test_run()
            if hyperparameters is not None or test_run.hyperparameters is None:
                test_run.hyperparameters = process_hyperparameters(
                    hyperparameters
                )
                test_run.prompts = process_prompts(hyperparameters)

            global_test_run_manager.configure_local_store(
                results_folder=display_config.results_folder,
                results_subfolder=display_config.results_subfolder,
            )
            # save test run
            global_test_run_manager.save_test_run(TEMP_FILE_PATH)

            if running_deepeval:
                return EvaluationResult(
                    test_results=test_results,
                    confident_link=None,
                    test_run_id=None,
                )

            res = global_test_run_manager.wrap_up_test_run(
                run_duration, display_table=False
            )
            if isinstance(res, tuple):
                confident_link, test_run_id = res
            else:
                confident_link = test_run_id = None

            # Offer the inspect TUI after all other run output has
            # flushed — mirrors the placement in
            # ``deepeval/evaluate/evaluate.py``.
            from deepeval.evaluate.inspect_prompt import (
                maybe_offer_inspect_tui,
            )

            maybe_offer_inspect_tui(global_test_run_manager, display_config)

            return EvaluationResult(
                test_results=test_results,
                confident_link=confident_link,
                test_run_id=test_run_id,
            )

    def evaluate(self, task: Task):
        coerce_to_task(task)
