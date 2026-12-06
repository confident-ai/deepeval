from bencheval.metrics import GEval
from bencheval.tracing import observe, update_current_trace
from bencheval.test_case import SingleTurnParams
from bencheval.test_case import ToolCall
from bencheval.dataset import EvaluationDataset

relevnacy = GEval(
    name="Relevancy",
    criteria="For the given input, the output should be relevant to the input.",
    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
    ],
)
correctness = GEval(
    name="Correctness",
    criteria="Given the expected output, determine whether the output is correct or not.",
    evaluation_params=[
        SingleTurnParams.EXPECTED_OUTPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
    ],
)


@observe()
def llm_app(input):
    update_current_trace(
        input=input,
        output="Hi",
        expected_output="Hi",
        retrieval_context=["Hi"],
        context=["Hi"],
        tools_called=[ToolCall(name="Hi")],
        expected_tools=[ToolCall(name="Hi")],
    )
    return "Hi"


dataset = EvaluationDataset()
dataset.pull(alias="New Dataset")

for golden in dataset.evals_iterator(metrics=[relevnacy, correctness]):
    llm_app(golden.input)
