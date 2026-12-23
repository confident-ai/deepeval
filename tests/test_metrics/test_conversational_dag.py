import asyncio
import os
import warnings
from typing import Dict, Optional

import pytest
from deepeval import evaluate
from deepeval.metrics import ConversationalDAGMetric, ConversationalGEval
from deepeval.metrics.dag import (
    DeepAcyclicGraph,
)
from deepeval.metrics.conversational_dag import (
    ConversationalTaskNode,
    ConversationalBinaryJudgementNode,
    ConversationalNonBinaryJudgementNode,
    ConversationalVerdictNode,
)
from deepeval.metrics.conversational_g_eval.conversational_g_eval import (
    ConversationalGEvalTemplate,
)
from deepeval.metrics.g_eval.utils import Rubric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import ConversationalTestCase, MultiTurnParams, Turn
from deepeval.metrics.dag.utils import (
    is_valid_dag_from_roots,
    extract_required_params,
    copy_graph,
    is_valid_dag,
)

requires_openai = pytest.mark.skipif(
    os.getenv("OPENAI_API_KEY") is None
    or not os.getenv("OPENAI_API_KEY").strip(),
    reason="OPENAI_API_KEY is not set",
)


class TestConversationalDeepAcyclicGraph:
    def test_is_valid_dag_true(self):
        leaf_false = ConversationalVerdictNode(verdict=False, score=0)
        leaf_true = ConversationalVerdictNode(verdict=True, score=10)
        judgement_node = ConversationalBinaryJudgementNode(
            criteria="?", children=[leaf_false, leaf_true]
        )
        root = ConversationalTaskNode(
            instructions="Extract",
            output_label="X",
            children=[judgement_node],
            evaluation_params=[MultiTurnParams.ROLE],
        )
        assert is_valid_dag_from_roots([root], multiturn=True) is True

    def test_is_acyclic_dag(self):
        node_a = ConversationalTaskNode(
            "Task A", output_label="A", evaluation_params=[], children=[]
        )
        node_b = ConversationalTaskNode(
            "Task B", output_label="B", evaluation_params=[], children=[node_a]
        )
        node_a.children.append(node_b)
        assert is_valid_dag_from_roots([node_a], multiturn=True) is False

    def test_is_valid_dag_deep_nested_mixed_nodes(self):
        leaf_false = ConversationalVerdictNode(verdict=False, score=0)
        leaf_true = ConversationalVerdictNode(verdict=True, score=10)
        inner_judge = ConversationalBinaryJudgementNode(
            criteria="Inner?", children=[leaf_false, leaf_true]
        )
        verdict_node = ConversationalVerdictNode(
            verdict="Yes", child=inner_judge
        )
        outer_judge = ConversationalNonBinaryJudgementNode(
            criteria="Outer?", children=[verdict_node]
        )
        task = ConversationalTaskNode(
            instructions="Top Task",
            output_label="deep",
            evaluation_params=[],
            children=[outer_judge],
        )
        assert is_valid_dag(task, multiturn=True) is True

    def test_binary_judge_2_values(self):
        verdict1 = ConversationalVerdictNode(verdict=True, score=10)
        verdict2 = ConversationalVerdictNode(verdict=False, score=5)
        verdict3 = ConversationalVerdictNode(verdict=True, score=0)
        with pytest.raises(ValueError):
            ConversationalBinaryJudgementNode(
                criteria="Should have strings in verdics",
                children=[verdict1, verdict2, verdict3],
            )

    def test_valid_non_binary(self):
        verdict1 = ConversationalVerdictNode(verdict="True", score=10)
        verdict2 = ConversationalVerdictNode(verdict="Idk", score=5)
        verdict3 = ConversationalVerdictNode(verdict="False", score=0)
        judge_node = ConversationalNonBinaryJudgementNode(
            criteria="Should have strings in verdics",
            children=[verdict1, verdict2, verdict3],
        )
        assert is_valid_dag(judge_node, multiturn=True) is True

    def test_invalid_non_binary(self):
        verdict1 = ConversationalVerdictNode(verdict=True, score=10)
        verdict2 = ConversationalVerdictNode(verdict=False, score=0)
        with pytest.raises(ValueError):
            ConversationalNonBinaryJudgementNode(
                criteria="Should have strings in verdics",
                children=[verdict1, verdict2],
            )

    def test_invalid_verdicts(self):
        leaf_false = ConversationalVerdictNode(verdict=False, score=0)
        leaf_true = ConversationalVerdictNode(verdict=False, score=10)
        with pytest.raises(ValueError):
            ConversationalBinaryJudgementNode(
                criteria="?", children=[leaf_false, leaf_true]
            )

    def test_extract_required_params(self):
        leaf_false = ConversationalVerdictNode(verdict=False, score=0)
        leaf_true = ConversationalVerdictNode(verdict=True, score=10)
        judgement_node = ConversationalBinaryJudgementNode(
            criteria="?",
            children=[leaf_false, leaf_true],
            evaluation_params=[MultiTurnParams.CONTENT],
        )
        task = ConversationalTaskNode(
            instructions="Extract something",
            output_label="abc",
            evaluation_params=[MultiTurnParams.ROLE],
            children=[judgement_node],
        )
        params = extract_required_params([task], multiturn=True)
        assert MultiTurnParams.ROLE in params
        assert MultiTurnParams.CONTENT in params
        assert len(params) == 2

    def test_invalid_child_type(self):
        invalid_child = "string_instead_of_node"
        with pytest.raises(TypeError):
            ConversationalTaskNode(
                instructions="Invalid task",
                output_label="X",
                evaluation_params=[],
                children=[invalid_child],
            )

    def test_extract_required_params_non_binary(self):
        leaf1 = ConversationalVerdictNode(verdict="A", score=0.1)
        leaf2 = ConversationalVerdictNode(verdict="B", score=0.2)
        non_binary = ConversationalNonBinaryJudgementNode(
            criteria="Evaluate this",
            children=[leaf1, leaf2],
            evaluation_params=[MultiTurnParams.CONTENT],
        )
        task = ConversationalTaskNode(
            instructions="Analyze",
            output_label="xyz",
            evaluation_params=[MultiTurnParams.ROLE],
            children=[non_binary],
        )
        params = extract_required_params([task], multiturn=True)
        assert MultiTurnParams.ROLE in params
        assert MultiTurnParams.CONTENT in params
        assert len(params) == 2

    def test_disallow_multiple_judgement_roots(self):
        leaf_false = ConversationalVerdictNode(verdict=False, score=0)
        leaf_true = ConversationalVerdictNode(verdict=True, score=10)
        judgement_node1 = ConversationalBinaryJudgementNode(
            criteria="?", children=[leaf_false, leaf_true]
        )
        judgement_node2 = ConversationalBinaryJudgementNode(
            criteria="?", children=[leaf_false, leaf_true]
        )
        with pytest.raises(ValueError):
            DeepAcyclicGraph(
                root_nodes=[judgement_node1, judgement_node2],
            )

    def test_only_score_or_child(self):
        leaf_false = ConversationalVerdictNode(verdict=False, score=0)
        with pytest.raises(ValueError):
            ConversationalVerdictNode(
                verdict=True, score=10, child=[leaf_false]
            )

    def test_allow_multiple_tasknode_roots(self):
        node1 = ConversationalTaskNode("Task 1", "Label1", [], [])
        node2 = ConversationalTaskNode("Task 2", "Label2", [], [])
        dag = DeepAcyclicGraph(root_nodes=[node1, node2])
        assert is_valid_dag(dag, multiturn=True) is True

    def test_copy_graph_isolated_and_deep(self):
        INSTRUCTIONS = "Instruction 1:"
        OUTPUT_LABEL = "Output label"
        CRITERIA = "Criteria: "

        leaf_false = ConversationalVerdictNode(verdict=False, score=0)
        leaf_true = ConversationalVerdictNode(verdict=True, score=10)
        judgement_node = ConversationalBinaryJudgementNode(
            criteria=CRITERIA, children=[leaf_false, leaf_true]
        )
        task = ConversationalTaskNode(
            instructions=INSTRUCTIONS,
            output_label=OUTPUT_LABEL,
            evaluation_params=[],
            children=[judgement_node],
        )
        dag = DeepAcyclicGraph(root_nodes=[task])

        copied = copy_graph(dag)
        copied_task = copied.root_nodes[0]
        copied_judge = copied_task.children[0]
        copied_leaf_false = copied_judge.children[0]
        copied_leaf_true = copied_judge.children[1]

        ids_set = {
            hash(dag),
            hash(leaf_false),
            hash(leaf_true),
            hash(judgement_node),
            hash(task),
            hash(copied),
            hash(copied_leaf_false),
            hash(copied_leaf_true),
            hash(copied_judge),
            hash(copied_task),
        }

        assert len(ids_set) == 10
        assert copied is not dag
        assert isinstance(copied_task, ConversationalTaskNode)
        assert isinstance(copied_judge, ConversationalBinaryJudgementNode)
        assert isinstance(copied_leaf_false, ConversationalVerdictNode)
        assert isinstance(copied_leaf_true, ConversationalVerdictNode)
        assert copied_task is not task
        assert copied_judge is not judgement_node
        assert copied_leaf_false is not leaf_false
        assert copied_leaf_true is not leaf_true
        assert copied_task.output_label == OUTPUT_LABEL
        assert copied_task.instructions == INSTRUCTIONS
        assert len(copied_task.children) == 1
        assert len(copied_judge.children) == 2
        assert copied_judge.criteria == CRITERIA
        assert copied_leaf_false.verdict is False
        assert copied_leaf_false.score == 0
        assert copied_leaf_true.verdict is True
        assert copied_leaf_true.score == 10

    def test_non_binary_node_in_dag(self):
        leaf1 = ConversationalVerdictNode(verdict="One", score=0.1)
        leaf2 = ConversationalVerdictNode(verdict="Two", score=0.3)
        leaf3 = ConversationalVerdictNode(verdict="Three", score=0.5)
        leaf4 = ConversationalVerdictNode(verdict="Four", score=0.7)
        non_binary = ConversationalNonBinaryJudgementNode(
            criteria="Evaluate based on: ",
            children=[leaf1, leaf2, leaf3, leaf4],
        )
        task = ConversationalTaskNode(
            instructions="Do task",
            output_label="test",
            evaluation_params=[],
            children=[non_binary],
        )
        dag = DeepAcyclicGraph(root_nodes=[task])
        assert is_valid_dag(dag, multiturn=True)

    def test_task_node_leaf(self):
        task = ConversationalTaskNode(
            instructions="Standalone task",
            output_label="standalone",
            evaluation_params=[MultiTurnParams.ROLE],
            children=[],
        )
        dag = DeepAcyclicGraph(root_nodes=[task])
        assert is_valid_dag_from_roots(dag.root_nodes, multiturn=True)

    def test_verdict_node_with_child(self):
        leaf = ConversationalVerdictNode(verdict=False, score=0.0)
        verdict = ConversationalVerdictNode(verdict=True, child=leaf)
        judge = ConversationalBinaryJudgementNode(
            "Pass?",
            children=[
                ConversationalVerdictNode(verdict=False, score=0),
                verdict,
            ],
        )
        task = ConversationalTaskNode("Check", "result", [], [judge])
        dag = DeepAcyclicGraph(root_nodes=[task])
        assert is_valid_dag_from_roots(dag.root_nodes, multiturn=True)

    def test_add_node_appends_and_returns(self):
        task = ConversationalTaskNode(
            instructions="Extract",
            output_label="X",
            evaluation_params=[MultiTurnParams.ROLE],
        )
        judge = ConversationalBinaryJudgementNode(criteria="?")
        returned = task.add_node(judge)
        assert returned is judge
        assert task.children == [judge]

    def test_add_verdict_score_leaf(self):
        judge = ConversationalBinaryJudgementNode(criteria="?")
        verdict = judge.add_verdict(True, score=10)
        assert isinstance(verdict, ConversationalVerdictNode)
        assert verdict.verdict is True
        assert verdict.score == 10
        assert verdict.child is None
        assert judge.children == [verdict]

    def test_add_verdict_then_sets_child(self):
        order = ConversationalNonBinaryJudgementNode(criteria="order?")
        judge = ConversationalBinaryJudgementNode(criteria="?")
        verdict = judge.add_verdict(True, then=order)
        assert verdict.child is order
        assert verdict.score is None

    def test_add_verdict_rejects_score_and_then(self):
        order = ConversationalNonBinaryJudgementNode(criteria="order?")
        judge = ConversationalBinaryJudgementNode(criteria="?")
        with pytest.raises(ValueError):
            judge.add_verdict(True, score=10, then=order)

    def test_top_down_builds_valid_diamond(self):
        extract = ConversationalTaskNode(
            instructions="Extract",
            output_label="X",
            evaluation_params=[MultiTurnParams.CONTENT],
        )
        headings = ConversationalBinaryJudgementNode(criteria="all three?")
        order = ConversationalNonBinaryJudgementNode(criteria="order?")
        extract.add_node(headings)
        extract.add_node(
            order
        )  # diamond: shared by extract and the True verdict
        headings.add_verdict(False, score=0)
        headings.add_verdict(True, then=order)
        order.add_verdict("Yes", score=10)
        order.add_verdict("No", score=0)

        dag = DeepAcyclicGraph(root_nodes=[extract])
        assert is_valid_dag_from_roots(dag.root_nodes, multiturn=True)
        assert dag.indegree[extract] == 0
        assert dag.indegree[order] == 2

    def test_build_time_validation_incomplete_binary(self):
        extract = ConversationalTaskNode(
            instructions="Extract",
            output_label="X",
            evaluation_params=[MultiTurnParams.ROLE],
        )
        judge = ConversationalBinaryJudgementNode(criteria="?")
        extract.add_node(judge)
        judge.add_verdict(True, score=10)  # only one verdict
        with pytest.raises(ValueError):
            DeepAcyclicGraph(root_nodes=[extract])

    def test_nonbinary_schema_deferred_to_build(self):
        order = ConversationalNonBinaryJudgementNode(criteria="order?")
        order.add_verdict("A", score=10)
        order.add_verdict("B", score=0)
        assert not hasattr(order, "_verdict_schema")
        DeepAcyclicGraph(root_nodes=[order])
        assert hasattr(order, "_verdict_schema")
        assert sorted(order._verdict_options) == ["A", "B"]


class TestConversationalTopDownBuilder:
    def test_top_down_build_emits_no_deprecation_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            extract = ConversationalTaskNode(
                instructions="Extract",
                output_label="X",
                evaluation_params=[MultiTurnParams.ROLE],
            )
            judge = ConversationalBinaryJudgementNode(criteria="?")
            extract.add_node(judge)
            judge.add_verdict(True, score=10)
            judge.add_verdict(False, score=0)
            DeepAcyclicGraph(root_nodes=[extract])
        assert not [
            w for w in caught if issubclass(w.category, DeprecationWarning)
        ]

    def test_bottom_up_children_emits_deprecation_warning(self):
        with pytest.warns(DeprecationWarning):
            ConversationalBinaryJudgementNode(
                criteria="?",
                children=[
                    ConversationalVerdictNode(verdict=False, score=0),
                    ConversationalVerdictNode(verdict=True, score=10),
                ],
            )

    def test_add_verdict_requires_score_or_then(self):
        judge = ConversationalBinaryJudgementNode(criteria="?")
        with pytest.raises(ValueError):
            judge.add_verdict(True)  # neither score nor then

    def test_binary_two_true_verdicts_raises_at_build(self):
        judge = ConversationalBinaryJudgementNode(criteria="?")
        judge.add_verdict(True, score=10)
        judge.add_verdict(True, score=0)
        with pytest.raises(ValueError):
            DeepAcyclicGraph(root_nodes=[judge])

    def test_binary_non_bool_verdict_raises_at_build(self):
        judge = ConversationalBinaryJudgementNode(criteria="?")
        judge.add_verdict("yes", score=10)
        judge.add_verdict("no", score=0)
        with pytest.raises(ValueError):
            DeepAcyclicGraph(root_nodes=[judge])

    def test_nonbinary_empty_raises_at_build(self):
        order = ConversationalNonBinaryJudgementNode(criteria="order?")
        with pytest.raises(ValueError):
            DeepAcyclicGraph(root_nodes=[order])

    def test_nonbinary_duplicate_verdicts_raises_at_build(self):
        order = ConversationalNonBinaryJudgementNode(criteria="order?")
        order.add_verdict("A", score=10)
        order.add_verdict("A", score=0)
        with pytest.raises(ValueError):
            DeepAcyclicGraph(root_nodes=[order])

    def test_task_node_with_verdict_child_raises_at_build(self):
        task = ConversationalTaskNode(
            instructions="Extract",
            output_label="X",
            evaluation_params=[MultiTurnParams.ROLE],
        )
        task.add_node(ConversationalVerdictNode(verdict=True, score=10))
        with pytest.raises(ValueError):
            DeepAcyclicGraph(root_nodes=[task])

    def test_cycle_via_add_node_raises_at_build(self):
        a = ConversationalTaskNode(
            instructions="A",
            output_label="A",
            evaluation_params=[MultiTurnParams.ROLE],
        )
        b = ConversationalTaskNode(
            instructions="B",
            output_label="B",
            evaluation_params=[MultiTurnParams.ROLE],
        )
        a.add_node(b)
        b.add_node(a)
        with pytest.raises(ValueError):
            DeepAcyclicGraph(root_nodes=[a])

    def test_copy_graph_top_down_is_warning_free_and_isolated(self):
        task = ConversationalTaskNode(
            instructions="Extract",
            output_label="X",
            evaluation_params=[MultiTurnParams.ROLE],
        )
        judge = ConversationalBinaryJudgementNode(criteria="criteria")
        task.add_node(judge)
        judge.add_verdict(True, score=10)
        judge.add_verdict(False, score=0)
        dag = DeepAcyclicGraph(root_nodes=[task])

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            copied = copy_graph(dag)
        assert not [
            w for w in caught if issubclass(w.category, DeprecationWarning)
        ]

        copied_task = copied.root_nodes[0]
        copied_judge = copied_task.children[0]
        assert copied is not dag
        assert isinstance(copied_task, ConversationalTaskNode)
        assert isinstance(copied_judge, ConversationalBinaryJudgementNode)
        assert copied_task is not task
        assert copied_judge is not judge
        assert copied_judge.criteria == "criteria"
        assert len(copied_judge.children) == 2
        assert {c.verdict for c in copied_judge.children} == {True, False}
        assert {c.score for c in copied_judge.children} == {10, 0}


@requires_openai
class TestConversationalDAGMetric:
    @staticmethod
    def _build_dag() -> DeepAcyclicGraph:
        summary = ConversationalTaskNode(
            instructions="Summarize the assistant's behaviour in the conversation.",
            output_label="Summary",
            evaluation_params=[MultiTurnParams.ROLE, MultiTurnParams.CONTENT],
        )
        judge = ConversationalBinaryJudgementNode(
            criteria="Did the assistant ultimately answer the user's weather question?"
        )
        summary.add_node(judge)
        judge.add_verdict(True, score=10)
        judge.add_verdict(False, score=0)
        return DeepAcyclicGraph(root_nodes=[summary])

    @staticmethod
    def _test_case() -> ConversationalTestCase:
        return ConversationalTestCase(
            turns=[
                Turn(role="user", content="What's the weather like today?"),
                Turn(role="assistant", content="Where do you live?"),
                Turn(role="user", content="Just tell me the weather in Paris"),
                Turn(
                    role="assistant",
                    content="The weather in Paris today is sunny and 24°C.",
                ),
            ],
            scenario="User asks about the weather.",
            expected_outcome="Assistant provides the weather information.",
        )

    def test_conversational_dag_metric_sync_measure(self):
        metric = ConversationalDAGMetric(
            name="Weather Answered", dag=self._build_dag(), async_mode=False
        )
        metric.measure(self._test_case())
        assert metric.score is not None
        assert 0 <= metric.score <= 1
        assert metric.reason is not None

    def test_conversational_dag_metric_async_measure(self):
        metric = ConversationalDAGMetric(
            name="Weather Answered", dag=self._build_dag(), async_mode=True
        )
        metric.measure(self._test_case())
        assert metric.score is not None
        assert 0 <= metric.score <= 1
        assert metric.reason is not None

    def test_conversational_dag_metric_via_evaluate(self):
        metric = ConversationalDAGMetric(
            name="Weather Answered", dag=self._build_dag()
        )
        evaluate([self._test_case()], [metric])


class ConversationalSharedNodeModel(DeepEvalBaseLLM):
    """Deterministic judge for conversational shared-node DAGs.

    ``task_outputs`` maps text in a TaskNode's instructions to its output, so
    tests can tell which branch's output reached a later prompt.
    """

    def __init__(
        self,
        binary_verdict: bool = True,
        non_binary_verdict: str = "Yes",
        task_outputs: Optional[Dict[str, str]] = None,
    ):
        self.binary_verdict = binary_verdict
        self.non_binary_verdict = non_binary_verdict
        self.task_outputs = task_outputs or {}
        self.schema_calls = []
        self.prompts = []
        super().__init__(model="conversational-shared-node-model")

    def load_model(self):
        return self

    def generate(self, prompt, schema=None, **kwargs):
        assert schema is not None
        self.schema_calls.append(schema.__name__)
        self.prompts.append((schema.__name__, prompt))

        if schema.__name__ == "TaskNodeOutput":
            for marker, output in self.task_outputs.items():
                if marker in prompt:
                    return schema(output=output)
            return schema(output="Sunny and 24°C.")
        if schema.__name__ == "BinaryJudgementVerdict":
            return schema(verdict=self.binary_verdict, reason="mocked")
        if schema.__name__ == "NonBinaryJudgementVerdict":
            return schema(verdict=self.non_binary_verdict, reason="mocked")

        raise AssertionError(f"Unexpected schema: {schema.__name__}")

    async def a_generate(self, prompt, schema=None, **kwargs):
        await asyncio.sleep(0)
        return self.generate(prompt, schema=schema, **kwargs)

    def get_model_name(self):
        return "conversational-shared-node-model"


class TestConversationalExclusiveVerdictSharedNode:
    """The graph builder is shared, so multi-turn must behave alike."""

    @staticmethod
    def _build_dag() -> DeepAcyclicGraph:
        params = [MultiTurnParams.ROLE, MultiTurnParams.CONTENT]
        judge = ConversationalBinaryJudgementNode(
            criteria="Did the assistant answer the question?",
            evaluation_params=params,
        )
        shared = ConversationalNonBinaryJudgementNode(
            criteria="Was the tone appropriate?",
            evaluation_params=params,
        )
        judge.add_verdict(True, then=shared)
        judge.add_verdict(False, then=shared)
        shared.add_verdict("Yes", score=10)
        shared.add_verdict("No", score=0)
        return DeepAcyclicGraph(root_nodes=[judge])

    @staticmethod
    def _build_task_branches_dag() -> DeepAcyclicGraph:
        """Each verdict reaches `shared` through its own TaskNode."""
        params = [MultiTurnParams.ROLE, MultiTurnParams.CONTENT]
        judge = ConversationalBinaryJudgementNode(
            criteria="Did the assistant answer the question?",
            evaluation_params=params,
        )
        answered = ConversationalTaskNode(
            instructions="Extract the answer",
            output_label="Answer",
        )
        refused = ConversationalTaskNode(
            instructions="Extract the reason for not answering",
            output_label="Answer",
        )
        shared = ConversationalNonBinaryJudgementNode(
            criteria="Was the tone appropriate?",
            evaluation_params=params,
        )
        answered.add_node(shared)
        refused.add_node(shared)
        shared.add_verdict("Yes", score=10)
        shared.add_verdict("No", score=0)
        judge.add_verdict(True, then=answered)
        judge.add_verdict(False, then=refused)
        return DeepAcyclicGraph(root_nodes=[judge])

    @staticmethod
    def _conversation() -> ConversationalTestCase:
        return ConversationalTestCase(
            turns=[
                Turn(role="user", content="What's the weather in Paris?"),
                Turn(role="assistant", content="Sunny and 24°C."),
            ],
        )

    @pytest.mark.parametrize("async_mode", [False, True])
    @pytest.mark.parametrize("binary_verdict", [True, False])
    def test_shared_node_runs_whichever_verdict_wins(
        self, async_mode, binary_verdict
    ):
        model = ConversationalSharedNodeModel(binary_verdict=binary_verdict)
        metric = ConversationalDAGMetric(
            name="Shared Node",
            dag=self._build_dag(),
            model=model,
            include_reason=False,
            async_mode=async_mode,
        )
        metric.measure(self._conversation(), _show_indicator=False)
        assert metric.score == 1.0
        assert model.schema_calls.count("NonBinaryJudgementVerdict") == 1

    @pytest.mark.parametrize("async_mode", [False, True])
    @pytest.mark.parametrize("binary_verdict", [True, False])
    def test_shared_node_behind_exclusive_task_branches_runs(
        self, async_mode, binary_verdict
    ):
        model = ConversationalSharedNodeModel(
            binary_verdict=binary_verdict,
            task_outputs={
                "Extract the answer": "ANSWERED-OUTPUT",
                "Extract the reason": "REFUSED-OUTPUT",
            },
        )
        metric = ConversationalDAGMetric(
            name="Shared Node",
            dag=self._build_task_branches_dag(),
            model=model,
            include_reason=False,
            async_mode=async_mode,
        )
        metric.measure(self._conversation(), _show_indicator=False)
        assert metric.score == 1.0
        assert model.schema_calls.count("TaskNodeOutput") == 1
        assert model.schema_calls.count("NonBinaryJudgementVerdict") == 1
        (shared_prompt,) = [
            prompt
            for schema, prompt in model.prompts
            if schema == "NonBinaryJudgementVerdict"
        ]
        won, lost = (
            ("ANSWERED", "REFUSED")
            if binary_verdict
            else ("REFUSED", "ANSWERED")
        )
        assert f"Answer:\n{won}-OUTPUT" in shared_prompt
        assert f"{lost}-OUTPUT" not in shared_prompt


CONVERSATIONAL_LEAF_RUBRIC = [
    Rubric(score_range=(1, 1), expected_outcome="Rude."),
    Rubric(score_range=(5, 5), expected_outcome="Excellent."),
]


class ConversationalGEvalLeafTemplate(ConversationalGEvalTemplate):
    """Marker template, only here to be recognised on the copied leaf."""


class ConversationalGEvalLeafModel(DeepEvalBaseLLM):
    """Deterministic judge that scores on the rubric it was shown.

    ``ConversationalGEval`` has no ``score_range``, always divides by 10,
    and asks for a 0-to-10 score whether or not there is a rubric. The
    rubric only adds or removes the Rubric block in the prompt, so it can
    move the score only by moving the judge: this one answers 5 when it is
    shown the 1-to-5 rubric and 10 when it is not.
    """

    def __init__(self, name: str = "conversational-geval-leaf-model"):
        self.schema_calls = []
        super().__init__(model=name)

    def load_model(self):
        return self

    def generate(self, prompt, schema=None, **kwargs):
        assert schema is not None
        self.schema_calls.append(schema.__name__)

        if schema.__name__ == "BinaryJudgementVerdict":
            return schema(verdict=True, reason="mocked")
        if schema.__name__ == "ReasonScore":
            saw_rubric = "Excellent." in prompt
            return schema(score=5 if saw_rubric else 10, reason="mocked")

        raise AssertionError(f"Unexpected schema: {schema.__name__}")

    async def a_generate(self, prompt, schema=None, **kwargs):
        await asyncio.sleep(0)
        return self.generate(prompt, schema=schema, **kwargs)

    def get_model_name(self):
        return self.name


def build_conversational_geval_leaf(
    model: DeepEvalBaseLLM, **kwargs
) -> ConversationalGEval:
    return ConversationalGEval(
        name="Tone",
        evaluation_params=[MultiTurnParams.CONTENT],
        evaluation_steps=["Score the tone against the rubric."],
        rubric=CONVERSATIONAL_LEAF_RUBRIC,
        model=model,
        **kwargs,
    )


class TestConversationalGEvalLeaf:
    """A ConversationalGEval leaf must keep its own configuration."""

    @staticmethod
    def _conversation() -> ConversationalTestCase:
        return ConversationalTestCase(
            turns=[
                Turn(role="user", content="Can you help me?"),
                Turn(role="assistant", content="Of course, happy to help."),
            ],
        )

    @staticmethod
    def _build_metric(
        leaf: ConversationalGEval, model, async_mode: bool
    ) -> ConversationalDAGMetric:
        judge = ConversationalBinaryJudgementNode(
            criteria="Did the assistant reply at all?",
            evaluation_params=[MultiTurnParams.CONTENT],
        )
        judge.add_verdict(True, then=leaf)
        judge.add_verdict(False, score=0)
        return ConversationalDAGMetric(
            name="Tone",
            dag=DeepAcyclicGraph(root_nodes=[judge]),
            model=model,
            include_reason=False,
            async_mode=async_mode,
        )

    @classmethod
    def _copy_leaf(
        cls, leaf: ConversationalGEval, dag_model
    ) -> ConversationalGEval:
        metric = cls._build_metric(leaf, dag_model, async_mode=False)
        verdict_node = next(
            child
            for child in metric.dag.root_nodes[0].children
            if child.verdict is True
        )
        return verdict_node._build_child_metric(metric)

    @pytest.mark.parametrize("async_mode", [False, True])
    def test_rubric_scores_the_same_inside_the_dag(self, async_mode):
        """The rubric reaches the judge standalone, so it must in the DAG."""
        standalone = build_conversational_geval_leaf(
            ConversationalGEvalLeafModel(), async_mode=async_mode
        )
        standalone_score = standalone.measure(
            self._conversation(), _show_indicator=False
        )
        assert standalone_score == 0.5

        model = ConversationalGEvalLeafModel()
        metric = self._build_metric(
            build_conversational_geval_leaf(model, async_mode=async_mode),
            model,
            async_mode=async_mode,
        )
        dag_score = metric.measure(self._conversation(), _show_indicator=False)

        assert dag_score == standalone_score

    def test_child_metric_keeps_its_own_settings_and_the_dag_judge(self):
        """Only the judge is the DAG's; the rest belongs to the leaf."""
        dag_model = ConversationalGEvalLeafModel("dag-judge")
        leaf = build_conversational_geval_leaf(
            ConversationalGEvalLeafModel("leaf-judge"),
            strict_mode=True,
            top_logprobs=5,
            async_mode=False,
            flaky=True,
            verbose_mode=True,
            _include_g_eval_suffix=False,
            evaluation_template=ConversationalGEvalLeafTemplate,
        )
        # A custom judge is never native, so flip the flag by hand to stand in for
        # a leaf that carries a native one. Building a real native model here would
        # drag in an optional provider package that CI does not install.
        leaf.using_native_model = True

        copied = self._copy_leaf(leaf, dag_model)

        assert copied.rubric == CONVERSATIONAL_LEAF_RUBRIC
        assert copied.strict_mode is True
        assert copied.top_logprobs == 5
        assert copied.async_mode is False
        assert copied.flaky is True
        assert copied._include_g_eval_suffix is False
        assert copied.evaluation_template is ConversationalGEvalLeafTemplate
        # The leaf asked to be verbose; the DAG silences it on purpose.
        assert copied.verbose_mode is False
        # The DAG's judge replaces the leaf's own model and 'using_native_model'
        # is re-derived from it. Overriding an *explicit* model is a known
        # defect that this fix deliberately leaves alone, not behaviour worth
        # wanting; the assertions stay because they are the only thing pinning
        # the injection a leaf without a model of its own depends on.
        assert copied.model is dag_model
        assert copied.evaluation_model == "dag-judge"
        assert copied.using_native_model is False

    def test_child_metric_keeps_a_threshold_strict_mode_did_not_set(self):
        """'threshold' has to survive the copy on its own, not via strict_mode."""
        leaf = build_conversational_geval_leaf(
            ConversationalGEvalLeafModel("leaf-judge"), threshold=0.9
        )

        copied = self._copy_leaf(
            leaf, ConversationalGEvalLeafModel("dag-judge")
        )

        assert copied.strict_mode is False
        assert copied.threshold == 0.9


def test_task_node_renders_conversation_level_params_once():
    test_case = ConversationalTestCase(
        turns=[
            Turn(role="user", content="Where is Dr. Lee?"),
            Turn(role="assistant", content="Room 4."),
        ],
        context=["Dr. Lee is in room 4"],
        user_description="A patient",
        chatbot_role="A receptionist",
    )
    node = ConversationalTaskNode(
        instructions="Summarize",
        output_label="Summary",
        children=[],
        evaluation_params=[
            MultiTurnParams.CONTENT,
            MultiTurnParams.CONTEXT,
            MultiTurnParams.USER_DESCRIPTION,
            MultiTurnParams.CHATBOT_ROLE,
        ],
    )

    text = node._resolve_text(test_case, None, {})

    assert text.count("Content:") == 2
    assert text.count("Context:\n['Dr. Lee is in room 4']") == 1
    assert text.count("User Description:\nA patient") == 1
    assert text.count("Chatbot Role:\nA receptionist") == 1
