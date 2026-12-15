import pytest

from deepeval.confident.api import ConfidentApiError
from deepeval.dataset import (
    ConversationalGolden,
    DatasetIngestionTaskInput,
    EvaluationDataset,
    Filter,
    FilterGroup,
    FilterSet,
    GenerationMode,
    Golden,
    IngestionDataModel,
    list_datasets,
)
from tests.test_core.helpers import install_fake_api

DATASETS = "/v2/datasets"
LINK = "https://app.test/datasets/d1"


@pytest.fixture
def server(monkeypatch):
    fake = install_fake_api(monkeypatch)
    fake.route(
        "GET",
        DATASETS,
        {"datasets": [{"id": "d1", "alias": "capitals", "multiTurn": False}]},
    )
    return fake


def _dataset():
    return EvaluationDataset(confident_api_key="test-key")


SINGLE_TURN_GOLDEN = {
    "id": "g1",
    "input": "What is the capital of France?",
    "actualOutput": None,
    "expectedOutput": "Paris",
    "context": None,
    "retrievalContext": None,
    "toolsCalled": None,
    "expectedTools": None,
    "tokenCost": None,
    "inputTokenCount": None,
    "outputTokenCount": None,
    "additionalMetadata": None,
    "expectations": None,
    "comments": None,
    "sourceFile": None,
    "sourceFiles": ["geography.pdf"],
    "finalized": True,
    "customColumnKeyValues": {"region": "EU"},
    "tags": ["geography"],
}


class TestAliasResolution:
    def test_resolves_only_the_exact_alias_when_the_server_returns_every_dataset(
        self, server
    ):
        server.route(
            "GET",
            DATASETS,
            {
                "datasets": [
                    {"id": "d0", "alias": "capitals 2", "multiTurn": False},
                    {"id": "d1", "alias": "capitals", "multiTurn": False},
                ]
            },
        )
        server.route("GET", "/v2/datasets/d1/goldens/g1", SINGLE_TURN_GOLDEN)

        _dataset().get_golden("g1", alias="capitals")

        assert server.calls[0]["params"] == {"alias": "capitals"}
        assert server.calls[1]["path"] == "/v2/datasets/d1/goldens/g1"

    def test_raises_when_no_dataset_has_exactly_that_alias(self, server):
        server.route(
            "GET",
            DATASETS,
            {
                "datasets": [
                    {"id": "d1", "alias": "Capitals", "multiTurn": False}
                ]
            },
        )

        with pytest.raises(
            ConfidentApiError,
            match="No dataset with alias 'capitals' exists in your project.",
        ):
            _dataset().get_golden("g1", alias="capitals")

    def test_uses_dataset_id_without_looking_up_an_alias(self, server):
        server.route("GET", "/v2/datasets/d9/goldens/g1", SINGLE_TURN_GOLDEN)

        _dataset().get_golden("g1", dataset_id="d9")

        assert [call["path"] for call in server.calls] == [
            "/v2/datasets/d9/goldens/g1"
        ]

    def test_rejects_alias_and_dataset_id_together(self, server):
        with pytest.raises(ValueError, match="not both"):
            _dataset().get_golden("g1", alias="capitals", dataset_id="d1")

        assert server.calls == []

    def test_falls_back_to_the_pulled_dataset_alias(self, server):
        server.route("GET", "/v2/datasets/d1/goldens/g1", SINGLE_TURN_GOLDEN)
        dataset = _dataset()
        dataset._alias = "capitals"

        dataset.get_golden("g1")

        assert server.calls[0]["params"] == {"alias": "capitals"}

    def test_requires_an_alias_or_dataset_id_when_nothing_was_pulled(
        self, server
    ):
        with pytest.raises(ValueError, match="pull the dataset first"):
            _dataset().get_golden("g1")

        assert server.calls == []


def test_list_datasets_returns_each_dataset_summary(server):
    datasets = list_datasets()

    assert server.calls[0]["method"] == "GET"
    assert server.calls[0]["params"] is None
    assert [(d.id, d.alias, d.multi_turn) for d in datasets] == [
        ("d1", "capitals", False)
    ]


class TestGetGolden:
    def test_returns_a_single_turn_golden_linked_to_its_dataset(self, server):
        server.route("GET", "/v2/datasets/d1/goldens/g1", SINGLE_TURN_GOLDEN)

        golden = _dataset().get_golden("g1", alias="capitals")

        assert isinstance(golden, Golden)
        assert golden.id == "g1"
        assert golden.expected_output == "Paris"
        assert golden.tags == ["geography"]
        assert golden.source_files == ["geography.pdf"]
        assert golden._dataset_alias == "capitals"
        assert golden._dataset_id == "d1"

    def test_returns_a_conversational_golden_for_a_multi_turn_dataset(
        self, server
    ):
        server.route(
            "GET",
            "/v2/datasets/d1/goldens/g2",
            {
                "id": "g2",
                "scenario": "A customer asks for a refund",
                "expectedOutcome": "The refund is issued",
                "expectedTools": None,
                "userDescription": "An impatient customer",
                "turns": [{"role": "user", "content": "I want a refund"}],
                "context": None,
                "additionalMetadata": None,
                "expectations": None,
                "comments": None,
                "sourceFile": None,
                "sourceFiles": [],
                "finalized": True,
                "tags": [],
            },
        )

        golden = _dataset().get_golden("g2", dataset_id="d1")

        assert isinstance(golden, ConversationalGolden)
        assert golden.turns[0].content == "I want a refund"
        assert golden._dataset_alias is None
        assert golden._dataset_id == "d1"


class TestPushGolden:
    def test_creates_the_golden_in_the_given_version_and_returns_its_id(
        self, server
    ):
        server.route(
            "POST", "/v2/datasets/d1/goldens", {"id": "g-new"}, link=LINK
        )
        golden = Golden(
            input="What is the capital of Spain?",
            expected_output="Madrid",
            tags=["geography"],
            source_files=["spain.pdf"],
        )

        golden_id = _dataset().push_golden(
            golden, version="00.00.02", alias="capitals"
        )

        assert golden_id == "g-new"
        assert golden.id == "g-new"
        assert server.calls[-1]["json"] == {
            "golden": {
                "input": "What is the capital of Spain?",
                "expectedOutput": "Madrid",
                "sourceFiles": ["spain.pdf"],
                "tags": ["geography"],
                "finalized": True,
            },
            "version": "00.00.02",
        }

    def test_omits_the_version_when_none_is_given(self, server):
        server.route("POST", "/v2/datasets/d1/goldens", {"id": "g-new"})

        _dataset().push_golden(
            Golden(input="q"), finalized=False, dataset_id="d1"
        )

        assert server.calls[-1]["json"] == {
            "golden": {"input": "q", "finalized": False}
        }


def test_update_golden_leaves_stored_tags_alone_when_the_golden_has_none(
    server,
):
    server.route("PUT", "/v1/datasets/capitals/goldens/g1", None)

    _dataset().update_golden(Golden(id="g1", input="q"), alias="capitals")

    body = server.calls[-1]["json"]
    assert "tags" not in body
    assert "sourceFiles" not in body


class TestIngestionTasks:
    TASKS = "/v2/datasets/d1/dataset-ingestion-tasks"
    TASK = "/v2/datasets/d1/dataset-ingestion-tasks/t1"
    TASK_DATA = {
        "id": "t1",
        "name": "Production chats",
        "description": None,
        "enabled": True,
        "sampleRate": 0.25,
        "dataModel": "TRACE",
        "filters": None,
        "spanType": None,
        "maxGoldens": 100,
        "inputTransformerId": None,
        "outputTransformerId": None,
        "turnsTransformerId": None,
        "includeInput": True,
        "includeActualOutput": True,
        "includeExpectedOutput": False,
        "includeRetrievalContext": False,
        "includeContext": False,
        "includeToolsCalled": False,
        "includeExpectedTools": False,
        "includeTurns": False,
        "includeUserDescription": False,
        "userDescription": None,
        "personaId": None,
        "journeyId": None,
        "interruptionMinTurns": None,
        "interruptionMaxTurns": None,
        "interruptionOverlap": None,
        "tags": [],
        "metadata": None,
        "assignmentStrategy": "ROUND_ROBIN",
        "reviewers": [
            {
                "id": "u1",
                "email": "ana@example.com",
                "name": "Ana",
                "image": None,
            }
        ],
        "createdAt": "2026-12-01T10:00:00.000Z",
        "updatedAt": "2026-12-02T10:00:00.000Z",
    }

    def test_lists_tasks_filtered_by_data_model(self, server):
        server.route(
            "GET",
            self.TASKS,
            {
                "datasetIngestionTasks": [
                    {
                        "id": "t1",
                        "name": "Production chats",
                        "enabled": True,
                        "dataModel": "TRACE",
                    }
                ]
            },
        )

        tasks = _dataset().list_ingestion_tasks(
            data_model="TRACE", alias="capitals"
        )

        assert server.calls[-1]["params"] == {"dataModel": "TRACE"}
        assert tasks[0].id == "t1"
        assert tasks[0].data_model == IngestionDataModel.TRACE

    def test_lists_every_task_when_no_data_model_is_given(self, server):
        server.route("GET", self.TASKS, {"datasetIngestionTasks": []})

        assert _dataset().list_ingestion_tasks(dataset_id="d1") == []
        assert server.calls[-1]["params"] is None

    def test_creates_a_task_from_only_the_fields_that_were_set(self, server):
        server.route("POST", self.TASKS, {"id": "t1"}, link=LINK)
        task = DatasetIngestionTaskInput(
            name="Production chats",
            data_model=IngestionDataModel.TRACE,
            sample_rate=0.25,
            filters=FilterSet(
                operator="AND",
                groups=[
                    FilterGroup(
                        operator="OR",
                        filters=[
                            Filter(
                                category="Trace Name",
                                condition="Is",
                                value="chat",
                            )
                        ],
                    )
                ],
            ),
            include_input=True,
            reviewer_emails=["ana@example.com"],
        )

        task_id = _dataset().create_ingestion_task(task, alias="capitals")

        assert task_id == "t1"
        assert server.calls[-1]["json"] == {
            "name": "Production chats",
            "dataModel": "TRACE",
            "sampleRate": 0.25,
            "filters": {
                "operator": "AND",
                "groups": [
                    {
                        "operator": "OR",
                        "filters": [
                            {
                                "category": "Trace Name",
                                "condition": "Is",
                                "value": "chat",
                            }
                        ],
                    }
                ],
            },
            "includeInput": True,
            "reviewerEmails": ["ana@example.com"],
        }

    def test_gets_a_task_with_its_reviewers(self, server):
        server.route("GET", self.TASK, self.TASK_DATA)

        task = _dataset().get_ingestion_task("t1", dataset_id="d1")

        assert task.name == "Production chats"
        assert task.sample_rate == 0.25
        assert task.max_goldens == 100
        assert task.reviewers[0].email == "ana@example.com"

    def test_update_sends_a_field_set_to_none_so_the_server_clears_it(
        self, server
    ):
        server.route("PUT", self.TASK, self.TASK_DATA)

        _dataset().update_ingestion_task(
            "t1",
            DatasetIngestionTaskInput(enabled=False, max_goldens=None),
            dataset_id="d1",
        )

        assert server.calls[-1]["json"] == {
            "enabled": False,
            "maxGoldens": None,
        }

    def test_deletes_a_task(self, server):
        server.route("DELETE", self.TASK, {"id": "t1"})

        _dataset().delete_ingestion_task("t1", dataset_id="d1")

        assert server.calls[-1]["method"] == "DELETE"
        assert server.calls[-1]["path"] == self.TASK


def test_run_evaluation_sends_only_the_given_options(server):
    server.route(
        "POST",
        "/v2/datasets/d1/run",
        {"id": "run-1", "testCaseCount": 12},
        link=LINK,
    )

    run = _dataset().run_evaluation(
        evaluator_collection="RAG metrics",
        generation_mode=GenerationMode.PROMPT,
        prompt_alias="greeting",
        variables_mapping={"question": "Input"},
        alias="capitals",
    )

    assert run.id == "run-1"
    assert run.test_case_count == 12
    assert server.calls[-1]["json"] == {
        "evaluatorCollection": "RAG metrics",
        "promptAlias": "greeting",
        "generationMode": "PROMPT",
        "variablesMapping": {"question": "Input"},
    }


class TestCreateVersion:
    def test_keeps_the_dataset_id_rather_than_the_new_version_id(self, server):
        server.route(
            "GET",
            "/v1/datasets",
            {
                "datasets": [
                    {"id": "d1", "alias": "capitals", "multiTurn": False}
                ]
            },
        )
        server.route(
            "POST",
            "/v1/datasets/capitals/versions",
            {"id": "version-row-id", "version": "00.00.02"},
        )
        dataset = _dataset()

        version = dataset.create_version("capitals")

        assert version == "00.00.02"
        assert (dataset._alias, dataset._id, dataset._version) == (
            "capitals",
            "d1",
            "00.00.02",
        )

    def test_goldens_added_afterwards_link_test_runs_to_the_dataset(
        self, server
    ):
        server.route(
            "GET",
            "/v1/datasets",
            {
                "datasets": [
                    {"id": "d1", "alias": "capitals", "multiTurn": False}
                ]
            },
        )
        server.route(
            "POST",
            "/v1/datasets/capitals/versions",
            {"id": "version-row-id", "version": "00.00.02"},
        )
        dataset = _dataset()
        dataset.create_version("capitals")

        dataset.goldens = [Golden(input="q")]

        golden = dataset.goldens[0]
        assert golden._dataset_id == "d1"
        assert golden._dataset_version == "00.00.02"

    def test_reuses_the_id_of_a_dataset_pulled_under_the_same_alias(
        self, server
    ):
        server.route(
            "POST",
            "/v1/datasets/capitals/versions",
            {"id": "version-row-id", "version": "00.00.02"},
        )
        dataset = _dataset()
        dataset._alias, dataset._id = "capitals", "d1"

        dataset.create_version("capitals")

        assert [call["path"] for call in server.calls] == [
            "/v1/datasets/capitals/versions"
        ]
        assert dataset._id == "d1"


class TestExpectedLabelsStayLocal:
    def test_push_golden_leaves_out_expected_labels(self, server):
        server.route("POST", "/v2/datasets/d1/goldens", {"id": "g-new"})

        _dataset().push_golden(
            Golden(input="q", expected_labels={"tone": "polite"}),
            dataset_id="d1",
        )

        assert "expectedLabels" not in server.calls[-1]["json"]["golden"]

    def test_push_leaves_out_expected_labels(self, server):
        server.route("POST", "/v1/datasets/capitals", None)
        dataset = EvaluationDataset(
            goldens=[
                ConversationalGolden(
                    scenario="s", expected_labels={"intent": "refund"}
                )
            ],
            confident_api_key="test-key",
        )

        dataset.push("capitals")

        pushed = server.calls[-1]["json"]["conversationalGoldens"][0]
        assert pushed["scenario"] == "s"
        assert "expectedLabels" not in pushed
