import pytest
import os
import tempfile
import json
import csv
from deepeval.dataset import EvaluationDataset, Golden, ConversationalGolden
from deepeval.dataset.utils import (
    convert_convo_goldens_to_convo_test_cases,
    convert_goldens_to_test_cases,
)
from deepeval.test_case import (
    Turn,
    LLMTestCase,
    ConversationalTestCase,
    ToolCall,
    RetrievedContextData,
)


class TestSaveAndLoad:
    def test_dataset_save_load_goldens(self):
        """Load Goldens from both CSV and JSON and check their count and a sample field."""
        current_dir = os.path.dirname(os.path.abspath(__file__))

        json_path = os.path.join(current_dir, "goldens.json")
        csv_path = os.path.join(current_dir, "goldens.csv")

        dataset_json = EvaluationDataset()
        dataset_csv = EvaluationDataset()
        dataset_json.add_goldens_from_json_file(file_path=json_path)
        dataset_csv.add_goldens_from_csv_file(file_path=csv_path)

        assert len(dataset_json.goldens) == 15
        assert len(dataset_csv.goldens) == 15
        assert all(golden.input is not None for golden in dataset_json.goldens)
        assert all(golden.input is not None for golden in dataset_csv.goldens)
        assert all(golden.name is not None for golden in dataset_json.goldens)
        assert all(
            golden.comments is not None for golden in dataset_csv.goldens
        )

    @pytest.mark.parametrize("file_type", ["json", "jsonl", "csv"])
    @pytest.mark.parametrize("from_test_case", [False, True])
    def test_conversation_expected_tools_round_trip(
        self, tmp_path, file_type, from_test_case
    ):
        pinned = ToolCall(
            name="lookup", input_parameters={"query": "a,b"}, turn=1
        )
        turns = [
            Turn(role="user", content="Look that up."),
            Turn(role="assistant", content="Done."),
        ]
        dataset = EvaluationDataset()
        for expected in ([pinned], [], None):
            if from_test_case:
                dataset.add_test_case(
                    ConversationalTestCase(
                        scenario="Lookup", turns=turns, expected_tools=expected
                    )
                )
            else:
                dataset.add_golden(
                    ConversationalGolden(
                        scenario="Lookup", turns=turns, expected_tools=expected
                    )
                )

        path = dataset.save_as(
            file_type, tmp_path, include_test_cases=from_test_case
        )
        reloaded = EvaluationDataset()
        getattr(reloaded, f"add_goldens_from_{file_type}_file")(path)
        with_tool, no_tools, unspecified = reloaded.goldens
        assert with_tool.expected_tools is not None
        (tool,) = with_tool.expected_tools
        assert (tool.name, tool.input_parameters, tool.turn) == (
            "lookup",
            {"query": "a,b"},
            1,
        )
        assert no_tools.expected_tools == []
        assert unspecified.expected_tools is None

    def test_dataset_save_load_conversational_goldens(self):
        """Load ConversationalGoldens from both CSV and JSON and check their count and a sample field."""
        current_dir = os.path.dirname(os.path.abspath(__file__))

        json_path = os.path.join(current_dir, "convo_goldens.json")
        csv_path = os.path.join(current_dir, "convo_goldens.csv")

        dataset_json = EvaluationDataset()
        dataset_csv = EvaluationDataset()
        dataset_json.add_goldens_from_json_file(file_path=json_path)
        dataset_csv.add_goldens_from_csv_file(file_path=csv_path)

        assert len(dataset_json.goldens) == 15
        assert len(dataset_csv.goldens) == 15
        assert all(
            golden.scenario is not None for golden in dataset_json.goldens
        )
        assert all(
            golden.scenario is not None for golden in dataset_csv.goldens
        )
        assert all(
            golden.expected_tools is None for golden in dataset_csv.goldens
        )
        assert all(golden.name is not None for golden in dataset_json.goldens)
        assert all(
            golden.comments is not None for golden in dataset_csv.goldens
        )

    def test_save_as_creates_valid_json_and_csv(self):
        """Test saving goldens as JSON and CSV to temp files."""
        goldens = [
            Golden(
                input="Test input",
                expected_output="Test output",
                actual_output="Test output",
                retrieval_context=["context1"],
                context=["test"],
                source_file="source.txt",
                name="Name",
                comments="Comment",
            )
        ]
        dataset = EvaluationDataset(goldens)

        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = dataset.save_as(
                "json", directory=tmpdir, file_name="goldens_test"
            )
            assert os.path.exists(json_path)
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                assert isinstance(data, list)
                assert data[0]["input"] == "Test input"

            csv_path = dataset.save_as(
                "csv", directory=tmpdir, file_name="goldens_test_csv"
            )
            assert os.path.exists(csv_path)
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                rows = list(reader)
                header = rows[0]
                data_row = rows[1]
                assert header[0] == "input"
                assert data_row[0] == "Test input"

    def test_save_as_conversational_goldens_creates_valid_json_and_csv(self):
        """Test saving ConversationalGoldens as JSON and CSV to temp files."""
        convo_goldens = [
            ConversationalGolden(
                scenario="Book a flight to Tokyo",
                expected_outcome="User gets flight options",
                user_description="User is trying to find flights",
                context=["Flights", "Travel"],
                turns=[
                    Turn(role="user", content="Find me a flight to Tokyo"),
                    Turn(
                        role="assistant",
                        content="Here are some flight options to Tokyo",
                    ),
                ],
                name="Name",
                comments="Comment",
            )
        ]

        dataset = EvaluationDataset(convo_goldens)

        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = dataset.save_as(
                "json", directory=tmpdir, file_name="test_convo_json"
            )
            assert os.path.exists(json_path)
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                assert isinstance(data, list)
                assert data[0]["scenario"] == "Book a flight to Tokyo"
                assert "turns" in data[0]
                # Turns are now structured arrays, not lossy strings
                assert isinstance(data[0]["turns"], list)
                assert data[0]["turns"][0]["role"] == "user"
                assert (
                    data[0]["turns"][0]["content"]
                    == "Find me a flight to Tokyo"
                )

            csv_path = dataset.save_as(
                "csv", directory=tmpdir, file_name="test_convo_csv"
            )
            assert os.path.exists(csv_path)
            with open(csv_path, "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
                assert len(rows) >= 2
                assert "Book a flight to Tokyo" in rows[1]

    def test_save_as_includes_extra_single_turn_fields(self):
        """Single-turn JSON/CSV/JSONL include tools/metadata/custom columns."""
        goldens = [
            Golden(
                input="Ask",
                expected_output="Ans",
                actual_output="Ans",
                retrieval_context=["rctx"],
                context=["ctx"],
                source_file="src.txt",
                name="n",
                comments="c",
                tools_called=[
                    ToolCall(
                        name="search",
                        input_parameters={"q": "foo"},
                        output={"ok": True},
                    )
                ],
                expected_tools=[ToolCall(name="finalize")],
                additional_metadata={"k": "v"},
                custom_column_key_values={"col": "val"},
            )
        ]
        dataset = EvaluationDataset(goldens)

        with tempfile.TemporaryDirectory() as tmpdir:
            # JSON
            json_path = dataset.save_as(
                "json", directory=tmpdir, file_name="single_json"
            )
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                row = data[0]
                assert (
                    isinstance(row["tools_called"], list)
                    and row["tools_called"][0]["name"] == "search"
                )
                assert (
                    isinstance(row["expected_tools"], list)
                    and row["expected_tools"][0]["name"] == "finalize"
                )
                assert row["additional_metadata"]["k"] == "v"
                assert row["custom_column_key_values"]["col"] == "val"

            # JSONL
            jsonl_path = dataset.save_as(
                "jsonl", directory=tmpdir, file_name="single_jsonl"
            )
            with open(jsonl_path, "r", encoding="utf-8") as f:
                line = f.readline().strip()
                row = json.loads(line)
                assert (
                    isinstance(row["tools_called"], list)
                    and row["tools_called"][0]["name"] == "search"
                )
                assert (
                    isinstance(row["expected_tools"], list)
                    and row["expected_tools"][0]["name"] == "finalize"
                )
                assert row["additional_metadata"]["k"] == "v"
                assert row["custom_column_key_values"]["col"] == "val"

            # CSV
            csv_path = dataset.save_as(
                "csv", directory=tmpdir, file_name="single_csv"
            )
            with open(csv_path, "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
                header = rows[0]
                vals = rows[1]
                assert "tools_called" in header and "expected_tools" in header
                # Find column indices
                tools_idx = header.index("tools_called")
                expected_idx = header.index("expected_tools")
                meta_idx = header.index("additional_metadata")
                custom_idx = header.index("custom_column_key_values")
                # Validate JSON-encoded cells are present
                assert vals[tools_idx]
                assert vals[expected_idx]
                # Parse back to ensure valid JSON
                tools_arr = json.loads(vals[tools_idx])
                assert tools_arr[0]["name"] == "search"
                expected_arr = json.loads(vals[expected_idx])
                assert expected_arr[0]["name"] == "finalize"
                if vals[meta_idx]:
                    meta_obj = json.loads(vals[meta_idx])
                    assert meta_obj["k"] == "v"
                if vals[custom_idx]:
                    custom_obj = json.loads(vals[custom_idx])
                    assert custom_obj["col"] == "val"

    def test_save_as_round_trips_annotations_and_custom_columns(self):
        """A golden's annotations used to be dropped on the way back in: jsonl
        never wrote them, and no loader read a custom column."""
        golden = Golden(
            input="q",
            actual_output="a",
            name="n",
            comments="c",
            source_file="src.txt",
            additional_metadata={"flagged": True},
            custom_column_key_values={"owner": "platform"},
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            for fmt, loader in (
                ("json", "add_goldens_from_json_file"),
                ("csv", "add_goldens_from_csv_file"),
                ("jsonl", "add_goldens_from_jsonl_file"),
            ):
                path = EvaluationDataset([golden]).save_as(
                    fmt, directory=tmpdir, file_name=f"annotated_{fmt}"
                )
                reloaded = EvaluationDataset()
                getattr(reloaded, loader)(path)
                loaded = reloaded.goldens[0]
                assert loaded.name == "n", fmt
                assert loaded.comments == "c", fmt
                assert loaded.source_file == "src.txt", fmt
                # json.dumps writes `true`, which ast.literal_eval cannot read
                assert loaded.additional_metadata == {"flagged": True}, fmt
                assert loaded.custom_column_key_values == {
                    "owner": "platform"
                }, fmt

    def test_save_as_round_trips_retrieval_context_data(self):
        """save_as serializes a RetrievedContextData (a type-allowed member of
        Golden.retrieval_context that used to crash the save) as a namespaced,
        reconstructable marker, and the matching loaders rebuild it. So
        retrieval_context survives a save/load round-trip losslessly (source
        preserved) in all three formats. Plain strings and None pass through."""
        goldens = [
            Golden(
                input="q",
                actual_output="a",
                retrieval_context=[
                    RetrievedContextData(context="c", source="s"),
                    "plain",
                ],
            ),
            Golden(input="q3", actual_output="a3", retrieval_context=None),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            # On disk, a RetrievedContextData is a marker, not a raw model
            json_path = EvaluationDataset(goldens).save_as(
                "json", directory=tmpdir, file_name="rc_json"
            )
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            assert data[0]["retrieval_context"] == [
                "deepeval_source=s,deepeval_context=c",
                "plain",
            ]
            assert data[1]["retrieval_context"] is None

            # Each loader rebuilds RetrievedContextData losslessly
            for fmt, loader in (
                ("json", "add_goldens_from_json_file"),
                ("csv", "add_goldens_from_csv_file"),
                ("jsonl", "add_goldens_from_jsonl_file"),
            ):
                path = EvaluationDataset(goldens).save_as(
                    fmt, directory=tmpdir, file_name=f"rc_{fmt}"
                )
                reloaded = EvaluationDataset()
                getattr(reloaded, loader)(path)
                rc = reloaded.goldens[0].retrieval_context
                assert len(rc) == 2
                assert isinstance(rc[0], RetrievedContextData)
                assert rc[0].source == "s" and rc[0].context == "c"
                assert rc[1] == "plain"

    def test_save_as_round_trips_turn_retrieval_context_data(self):
        """Multi-turn goldens serialize through format_turns, which previously
        dropped the source of a Turn's RetrievedContextData. It now round-trips
        losslessly as well."""
        golden = ConversationalGolden(
            scenario="sc",
            expected_outcome="o",
            turns=[
                Turn(
                    role="user",
                    content="hi",
                    retrieval_context=[
                        RetrievedContextData(context="c", source="s"),
                    ],
                )
            ],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = EvaluationDataset([golden]).save_as(
                "json", directory=tmpdir, file_name="convo"
            )
            reloaded = EvaluationDataset()
            reloaded.add_goldens_from_json_file(path)
            rc = reloaded.goldens[0].turns[0].retrieval_context
            assert len(rc) == 1
            assert isinstance(rc[0], RetrievedContextData)
            assert rc[0].source == "s" and rc[0].context == "c"

    def test_save_as_includes_turn_fields_in_multi_turn_json_and_jsonl(self):
        """Multi-turn JSON/JSONL include full turn fields (user_id, tools)."""
        convo = [
            ConversationalGolden(
                scenario="s",
                expected_outcome="eo",
                user_description="ud",
                context=["ctx"],
                turns=[
                    Turn(
                        role="user",
                        content="hi",
                        user_id="u1",
                        retrieval_context=["r"],
                        tools_called=[ToolCall(name="t")],
                        additional_metadata={"mk": "mv"},
                    ),
                ],
                name="n",
                comments="c",
                additional_metadata={"gk": "gv"},
                custom_column_key_values={"col": "val"},
            )
        ]
        dataset = EvaluationDataset(convo)

        with tempfile.TemporaryDirectory() as tmpdir:
            p_json = dataset.save_as(
                "json", directory=tmpdir, file_name="convo_json"
            )
            with open(p_json, "r", encoding="utf-8") as f:
                data = json.load(f)[0]
                turns = data["turns"]
                assert isinstance(turns, list) and turns[0]["user_id"] == "u1"
                assert isinstance(turns[0]["tools_called"], list)
                assert turns[0]["tools_called"][0]["type"] == "FUNCTION"
                assert data["additional_metadata"]["gk"] == "gv"
                assert data["custom_column_key_values"]["col"] == "val"

            p_jsonl = dataset.save_as(
                "jsonl", directory=tmpdir, file_name="convo_jsonl"
            )
            with open(p_jsonl, "r", encoding="utf-8") as f:
                rec = json.loads(f.readline())
                turns = rec["turns"]
                assert isinstance(turns, list) and turns[0]["user_id"] == "u1"
                assert isinstance(turns[0]["tools_called"], list)
                assert turns[0]["tools_called"][0]["type"] == "FUNCTION"

    def test_add_goldens_from_jsonl_file_loads_single_turn_goldens(self):
        """Load single-turn goldens from JSONL and preserve extra fields."""
        goldens = [
            Golden(
                input="Ask",
                expected_output="Ans",
                actual_output="Ans",
                retrieval_context=["rctx"],
                context=["ctx"],
                tools_called=[ToolCall(name="search")],
                expected_tools=[ToolCall(name="finalize")],
                additional_metadata={"k": "v"},
                custom_column_key_values={"col": "val"},
            )
        ]
        dataset = EvaluationDataset(goldens)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = dataset.save_as(
                "jsonl", directory=tmpdir, file_name="single_jsonl"
            )

            loaded_dataset = EvaluationDataset()
            loaded_dataset.add_goldens_from_jsonl_file(path)

        loaded = loaded_dataset.goldens[0]
        assert loaded.input == "Ask"
        assert loaded.context == ["ctx"]
        assert loaded.retrieval_context == ["rctx"]
        assert loaded.tools_called[0].name == "search"
        assert loaded.expected_tools[0].name == "finalize"
        assert loaded.additional_metadata["k"] == "v"
        assert loaded.custom_column_key_values["col"] == "val"

    def test_add_goldens_from_jsonl_file_loads_conversational_goldens(self):
        """Load conversational goldens from JSONL and preserve turns."""
        goldens = [
            ConversationalGolden(
                scenario="Book a flight",
                expected_outcome="User gets options",
                user_description="Traveler",
                context=["travel"],
                turns=[
                    Turn(
                        role="user",
                        content="Find flights",
                        user_id="u1",
                        retrieval_context=["r"],
                        tools_called=[ToolCall(name="search")],
                    )
                ],
                additional_metadata={"k": "v"},
                custom_column_key_values={"col": "val"},
            )
        ]
        dataset = EvaluationDataset(goldens)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = dataset.save_as(
                "jsonl", directory=tmpdir, file_name="convo_jsonl"
            )

            loaded_dataset = EvaluationDataset()
            loaded_dataset.add_goldens_from_jsonl_file(path)

        loaded = loaded_dataset.goldens[0]
        assert loaded.scenario == "Book a flight"
        assert loaded.context == ["travel"]
        assert loaded.turns[0].user_id == "u1"
        assert loaded.turns[0].tools_called[0].name == "search"
        assert loaded.additional_metadata["k"] == "v"
        assert loaded.custom_column_key_values["col"] == "val"

    def test_add_goldens_from_json_file_rejects_mixed_variations(self):
        dataset = EvaluationDataset()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "mixed.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(
                    [
                        {"input": "single turn golden"},
                        {"scenario": "multi-turn golden"},
                    ],
                    f,
                )

            with pytest.raises(
                TypeError,
                match="You cannot add 'ConversationalGolden' to a single-turn dataset.",
            ):
                dataset.add_goldens_from_json_file(path)

    def test_add_goldens_from_csv_file_rejects_mixed_variations(self):
        dataset = EvaluationDataset()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "mixed.csv")
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["input", "scenario"])
                writer.writerow(["single turn golden", ""])
                writer.writerow(["", "multi-turn golden"])

            with pytest.raises(
                TypeError,
                match="You cannot add 'ConversationalGolden' to a single-turn dataset.",
            ):
                dataset.add_goldens_from_csv_file(path)

    def test_csv_leaves_absent_columns_as_none(self):
        """A column the file doesn't have must stay None rather than becoming
        an empty list, which reads as present to a metric's parameter check."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "minimal.csv")
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["input", "actual_output"])
                writer.writerow(["What is DeepEval?", "A framework."])

            test_cases = EvaluationDataset()
            test_cases.add_test_cases_from_csv_file(
                path, "input", "actual_output"
            )
            test_case = test_cases.test_cases[0]
            assert test_case.context is None
            assert test_case.retrieval_context is None
            assert test_case.tools_called is None
            assert test_case.expected_tools is None

            goldens = EvaluationDataset()
            goldens.add_goldens_from_csv_file(path)
            golden = goldens.goldens[0]
            assert golden.context is None
            assert golden.retrieval_context is None
            assert golden.tools_called is None
            assert golden.expected_tools is None

    def test_csv_keeps_empty_cells_of_a_declared_column_empty(self):
        """A column that exists but has an empty cell is an empty list, not None."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "empty-cell.csv")
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["input", "actual_output", "context"])
                writer.writerow(["What is DeepEval?", "A framework.", ""])

            dataset = EvaluationDataset()
            dataset.add_test_cases_from_csv_file(path, "input", "actual_output")
            assert dataset.test_cases[0].context == []

    def test_add_goldens_from_jsonl_file_rejects_mixed_variations(self):
        dataset = EvaluationDataset()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "mixed.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"scenario": "multi-turn golden"}) + "\n")
                f.write(json.dumps({"input": "single turn golden"}) + "\n")

            with pytest.raises(
                TypeError,
                match="You cannot add 'Golden' to a multi-turn dataset.",
            ):
                dataset.add_goldens_from_jsonl_file(path)

    def test_save_as_empty_dataset_raises_error(self):
        """Test that calling save_as on an empty dataset raises a ValueError."""
        dataset = EvaluationDataset()
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(ValueError, match="No goldens found"):
                dataset.save_as("json", directory=tmpdir)

    def test_save_as_includes_test_cases(self):
        """Check that test cases get included when include_test_cases=True."""
        test_case = LLMTestCase(
            input="input case",
            actual_output="actual",
            context=["test"],
            retrieval_context=["ctx"],
            name="Name",
            comments="Comment",
        )
        dataset = EvaluationDataset()
        dataset.add_test_case(test_case)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = dataset.save_as(
                "json", directory=tmpdir, include_test_cases=True
            )
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                assert any(item["input"] == "input case" for item in data)

    def test_save_as_includes_test_cases_round_trips_retrieval_context_data(
        self,
    ):
        """A RetrievedContextData on an included test case survives the
        include_test_cases save/load round-trip losslessly too (the
        test-case -> golden conversion no longer flattens it)."""
        test_case = LLMTestCase(
            input="input case",
            actual_output="actual",
            retrieval_context=[RetrievedContextData(context="c", source="s")],
        )
        dataset = EvaluationDataset()
        dataset.add_test_case(test_case)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = dataset.save_as(
                "json", directory=tmpdir, include_test_cases=True
            )
            reloaded = EvaluationDataset()
            reloaded.add_goldens_from_json_file(path)
            rc = reloaded.goldens[0].retrieval_context
            assert len(rc) == 1
            assert isinstance(rc[0], RetrievedContextData)
            assert rc[0].source == "s" and rc[0].context == "c"

    def test_save_as_includes_convo_test_cases(self):
        """Check that convo test cases get included when include_test_cases=True."""
        test_case = ConversationalTestCase(
            scenario="test case scenario",
            turns=[
                Turn(role="user", content="user content"),
                Turn(role="assistant", content="assistant content"),
            ],
            name="Name",
            comments="Comment",
        )
        dataset = EvaluationDataset()
        dataset._multi_turn = True
        dataset.add_test_case(test_case)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = dataset.save_as(
                "json", directory=tmpdir, include_test_cases=True
            )
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                assert any(
                    item["scenario"] == "test case scenario" for item in data
                )

    def test_convert_convo_goldens_to_test_cases_preserves_expected_outcome(
        self,
    ):
        goldens = [
            ConversationalGolden(
                scenario="Book a flight to Tokyo",
                expected_outcome="User gets flight options",
                turns=[
                    Turn(role="user", content="Find me a flight to Tokyo"),
                    Turn(
                        role="assistant",
                        content="Here are some flight options to Tokyo",
                    ),
                ],
            )
        ]

        test_cases = convert_convo_goldens_to_convo_test_cases(goldens)

        assert len(test_cases) == 1
        assert test_cases[0].expected_outcome == "User gets flight options"

    def test_save_as_csv_round_trips_context_via_test_case_loader(self):
        """save_as writes context as a JSON array cell, so the test case loader
        must read that (and still accept a '|' join from older files)."""
        golden = Golden(
            input="q",
            actual_output="out",
            expected_output="a",
            context=["c1", "c2"],
            retrieval_context=["r1", "r2"],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = EvaluationDataset([golden]).save_as(
                "csv", tmpdir, file_name="rt"
            )

            reloaded = EvaluationDataset()
            reloaded.add_test_cases_from_csv_file(
                file_path=path,
                input_col_name="input",
                actual_output_col_name="actual_output",
                expected_output_col_name="expected_output",
                context_col_name="context",
                retrieval_context_col_name="retrieval_context",
            )

            assert reloaded.test_cases[0].context == ["c1", "c2"]
            assert reloaded.test_cases[0].retrieval_context == ["r1", "r2"]

    def test_save_as_json_round_trips_null_tools_via_test_case_loader(self):
        """save_as writes goldens without tools as "tools_called": null, so the
        JSON test case loader must treat a null tools value as no tools."""
        goldens = [
            Golden(
                input="What's the weather?",
                actual_output="Sunny",
                tools_called=[ToolCall(name="get_weather")],
            ),
            Golden(input="Hi", actual_output="Hello"),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = EvaluationDataset(goldens).save_as(
                "json", tmpdir, file_name="rt"
            )

            reloaded = EvaluationDataset()
            reloaded.add_test_cases_from_json_file(
                file_path=path,
                input_key_name="input",
                actual_output_key_name="actual_output",
                tools_called_key_name="tools_called",
                expected_tools_key_name="expected_tools",
            )

            assert len(reloaded.test_cases) == 2
            assert reloaded.test_cases[0].tools_called == [
                ToolCall(name="get_weather")
            ]
            assert reloaded.test_cases[0].expected_tools == []
            assert reloaded.test_cases[1].tools_called == []
            assert reloaded.test_cases[1].expected_tools == []

    def test_save_as_csv_jsonl_round_trips_pipe_inside_list_items(self):
        """A '|' inside context/retrieval_context must survive save_as csv/jsonl.

        Joining on '|' without escaping used to explode one RAG chunk into many
        items (shell pipelines, markdown tables), then reload silently.
        """
        context = ["cat access.log | grep ERROR", "no pipe here"]
        retrieval_context = [
            "| Plan | Price |\n| --- | --- |\n| Pro | $20 |",
            "plain chunk",
        ]
        golden = Golden(
            input="How much is Pro?",
            actual_output="$20",
            context=list(context),
            retrieval_context=list(retrieval_context),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            for file_type, loader in (
                ("jsonl", "add_goldens_from_jsonl_file"),
                ("csv", "add_goldens_from_csv_file"),
            ):
                path = EvaluationDataset([golden]).save_as(
                    file_type,
                    directory=tmpdir,
                    file_name=f"pipe_{file_type}",
                )
                reloaded = EvaluationDataset()
                getattr(reloaded, loader)(path)
                loaded = reloaded.goldens[0]
                assert loaded.context == context, (
                    file_type,
                    loaded.context,
                )
                assert loaded.retrieval_context == retrieval_context, (
                    file_type,
                    loaded.retrieval_context,
                )

            csv_path = EvaluationDataset([golden]).save_as(
                "csv",
                directory=tmpdir,
                file_name="pipe_test_cases",
                include_test_cases=True,
            )
            from_cases = EvaluationDataset()
            from_cases.add_test_cases_from_csv_file(
                file_path=csv_path,
                input_col_name="input",
                actual_output_col_name="actual_output",
            )
            case = from_cases.test_cases[0]
            assert case.context == context
            assert case.retrieval_context == retrieval_context

    def test_csv_jsonl_loaders_still_accept_pipe_joined_cells(self):
        """Files written before list cells became JSON arrays still load."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "legacy.csv")
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(
                    ["input", "actual_output", "context", "retrieval_context"]
                )
                writer.writerow(["q", "a", "c1|c2", "r1|r2"])

            goldens = EvaluationDataset()
            goldens.add_goldens_from_csv_file(csv_path)
            assert goldens.goldens[0].context == ["c1", "c2"]
            assert goldens.goldens[0].retrieval_context == ["r1", "r2"]

            cases = EvaluationDataset()
            cases.add_test_cases_from_csv_file(
                csv_path, "input", "actual_output"
            )
            assert cases.test_cases[0].context == ["c1", "c2"]
            assert cases.test_cases[0].retrieval_context == ["r1", "r2"]

            jsonl_path = os.path.join(tmpdir, "legacy.jsonl")
            with open(jsonl_path, "w", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "input": "q",
                            "actual_output": "a",
                            "context": "c1|c2",
                            "retrieval_context": "r1|r2",
                        }
                    )
                    + "\n"
                )

            jsonl = EvaluationDataset()
            jsonl.add_goldens_from_jsonl_file(jsonl_path)
            assert jsonl.goldens[0].context == ["c1", "c2"]
            assert jsonl.goldens[0].retrieval_context == ["r1", "r2"]


class TestDatasetVersion:
    def _pulled_dataset(self) -> EvaluationDataset:
        dataset = EvaluationDataset()
        dataset._alias = "my-dataset"
        dataset._id = "dataset-id"
        dataset._version = "00.00.03"
        return dataset

    def test_add_test_case_carries_dataset_version(self):
        dataset = self._pulled_dataset()
        test_case = LLMTestCase(input="What is 2 + 2?")

        dataset.add_test_case(test_case)

        assert test_case._dataset_id == "dataset-id"
        assert test_case._dataset_version == "00.00.03"

    def test_test_cases_setter_carries_dataset_version(self):
        dataset = self._pulled_dataset()
        test_case = LLMTestCase(input="What is 2 + 2?")

        dataset.test_cases = [test_case]

        assert test_case._dataset_version == "00.00.03"

    def test_goldens_setter_carries_dataset_version(self):
        dataset = self._pulled_dataset()
        golden = Golden(input="What is 2 + 2?")

        dataset.goldens = [golden]

        assert golden._dataset_version == "00.00.03"

    def test_converted_test_cases_carry_dataset_version(self):
        goldens = [Golden(input="What is 2 + 2?")]

        test_cases = convert_goldens_to_test_cases(
            goldens, "my-dataset", "dataset-id", "00.00.03"
        )

        assert test_cases[0]._dataset_id == "dataset-id"
        assert test_cases[0]._dataset_version == "00.00.03"

    def test_converted_convo_test_cases_carry_dataset_version(self):
        goldens = [
            ConversationalGolden(
                scenario="User books a flight",
                turns=[Turn(role="user", content="Book me a flight")],
            )
        ]

        test_cases = convert_convo_goldens_to_convo_test_cases(
            goldens, "my-dataset", "dataset-id", "00.00.03"
        )

        assert test_cases[0]._dataset_id == "dataset-id"
        assert test_cases[0]._dataset_version == "00.00.03"
