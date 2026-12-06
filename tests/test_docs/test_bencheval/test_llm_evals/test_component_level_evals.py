from typing import List
from openai import OpenAI

from bencheval.tracing import observe, update_current_span
from bencheval.test_case import LLMTestCase
from bencheval.metrics import AnswerRelevancyMetric

client = OpenAI()


def your_llm_app(input: str):
    def retriever(input: str):
        return ["Hardcoded text chunks from your vector database"]

    @observe(metrics=[AnswerRelevancyMetric()])
    def generator(input: str, retrieved_chunks: List[str]):
        res = (
            client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "system",
                        "content": "Use the provided context to answer the question.",
                    },
                    {
                        "role": "user",
                        "content": "\n\n".join(retrieved_chunks)
                        + "\n\nQuestion: "
                        + input,
                    },
                ],
            )
            .choices[0]
            .message.content
        )

        # Create test case at runtime
        update_current_span(
            test_case=LLMTestCase(input=input, actual_output=res)
        )

        return res

    return generator(input, retriever(input))


print(your_llm_app("How are you?"))


#################################

# from somewhere import your_async_llm_app # Replace with your async LLM app
# from bencheval.dataset import EvaluationDataset, Golden
# import asyncio

# dataset = EvaluationDataset(goldens=[Golden(input="...")])

# for golden in dataset.evals_iterator():
#     # Create task to invoke your async LLM app
#     task = asyncio.create_task(your_async_llm_app(golden.input))
#     dataset.evaluate(task)

##################################

# from somewhere import my_ai_agent # Replace with your AI agent
# import pytest
# from bencheval.dataset import Golden
# from bencheval import assert_test

# # Goldens from your dataset
# goldens = [Golden(input="...")]

# # Loop through goldens using pytest
# @pytest.mark.parametrize("golden", goldens)
# def test_my_ai_agent(golden: Golden):
#     my_ai_agent(golden.input)  # captures trace
#     assert_test(golden=golden)  # evaluates spans
