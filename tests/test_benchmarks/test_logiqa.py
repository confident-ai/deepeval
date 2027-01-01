from deepeval.benchmarks.logi_qa.logi_qa import LogiQA
from deepeval.benchmarks.logi_qa.task import LogiQATask


def test_load_necessary_reasoning_accepts_both_dataset_spellings():
    upstream = "Necessry Condtional Reasoning"
    necessary = LogiQATask.NECESSARY_CONDITIONAL_REASONING
    sufficient = LogiQATask.SUFFICIENT_CONDITIONAL_REASONING

    # Exercise the loader with local records, without fetching the benchmark.
    benchmark = LogiQA.__new__(LogiQA)
    benchmark.dataset = [
        {
            "text": "Read the passage.",
            "question": "Which option follows?",
            "options": ["first", "second", "third", "fourth"],
            "answer": answer,
            "type": labels,
        }
        for answer, labels in enumerate(
            [
                {upstream: True, necessary.value: None},
                {necessary.value: True},
                {upstream: True, necessary.value: True},
                {upstream: False, sufficient.value: True},
            ]
        )
    ]

    assert [
        golden.expected_output
        for golden in benchmark.load_benchmark_dataset(necessary)
    ] == ["A", "B", "C"]
    assert [
        golden.expected_output
        for golden in benchmark.load_benchmark_dataset(sufficient)
    ] == ["D"]


def _multi_type_rows():
    tasks = [
        LogiQATask.CATEGORICAL_REASONING,
        LogiQATask.SUFFICIENT_CONDITIONAL_REASONING,
        LogiQATask.DISJUNCTIVE_REASONING,
    ]

    def row(question, *types):
        return {
            "text": "Passage",
            "question": question,
            "options": ["w", "x", "y", "z"],
            "answer": 0,
            "type": {t.value: True for t in types},
        }

    # Q1 has two reasoning types, Q2 has one.
    return tasks, [row("Q1", tasks[0], tasks[2]), row("Q2", tasks[1])]


class _FixedModel:
    # Right on Q1 only (the correct answer is always A).
    def __init__(self):
        self.calls = 0

    def generate(self, prompt, schema=None):
        self.calls += 1
        answer = "A" if "Q1" in prompt else "B"
        return schema(answer=answer) if schema else answer


def test_evaluate_counts_a_multi_type_question_once():
    tasks, dataset = _multi_type_rows()
    model = _FixedModel()
    benchmark = LogiQA(tasks=tasks, n_shots=0, dataset=dataset)

    benchmark.evaluate(model)

    assert model.calls == 2
    assert benchmark.overall_score == 0.5
    # Per-type accuracy is unchanged: Q1 is right in both of its types.
    scores = dict(
        zip(benchmark.task_scores["Task"], benchmark.task_scores["Score"])
    )
    assert scores[tasks[0].value] == 1.0
    assert scores[tasks[2].value] == 1.0
    assert scores[tasks[1].value] == 0.0


def test_evaluate_batch_counts_a_multi_type_question_once():
    tasks, dataset = _multi_type_rows()
    benchmark = LogiQA(tasks=tasks, n_shots=0, dataset=dataset)
    batches = []

    class BatchModel(_FixedModel):
        def should_use_batch_generate(self):
            return True

        def batch_generate(self, prompts, schemas=None):
            from deepeval.benchmarks.schema import MultipleChoiceSchema

            batches.append(len(prompts))
            return [
                MultipleChoiceSchema(answer="A" if "Q1" in p else "B")
                for p in prompts
            ]

    benchmark.evaluate(BatchModel(), batch_size=2)

    assert sum(batches) == 2
    assert benchmark.overall_score == 0.5


def test_evaluate_batch_reuses_cached_question_in_mixed_batch():
    first = LogiQATask.CATEGORICAL_REASONING
    second = LogiQATask.DISJUNCTIVE_REASONING

    def row(question, *types):
        return {
            "text": "Passage",
            "question": question,
            "options": ["w", "x", "y", "z"],
            "answer": 0,
            "type": {t.value: True for t in types},
        }

    # Q1 is in both tasks, so the second task's batch holds a cached question
    # (Q1) next to a new one (Q2).
    dataset = [row("Q1", first, second), row("Q2", second)]
    benchmark = LogiQA(tasks=[first, second], n_shots=0, dataset=dataset)
    sent_prompts = []

    class BatchModel(_FixedModel):
        def should_use_batch_generate(self):
            return True

        def batch_generate(self, prompts, schemas=None):
            from deepeval.benchmarks.schema import MultipleChoiceSchema

            sent_prompts.append(list(prompts))
            return [
                MultipleChoiceSchema(answer="A" if "Q1" in p else "B")
                for p in prompts
            ]

    benchmark.evaluate(BatchModel(), batch_size=2)

    # Q1 is sent once (first task); only Q2 is sent for the second task.
    assert len(sent_prompts) == 2
    assert len(sent_prompts[0]) == 1 and "Q1" in sent_prompts[0][0]
    assert len(sent_prompts[1]) == 1 and "Q2" in sent_prompts[1][0]
    # The cached Q1 still shows up in the second task's scores and predictions.
    scores = dict(
        zip(benchmark.task_scores["Task"], benchmark.task_scores["Score"])
    )
    assert scores[first.value] == 1.0
    assert scores[second.value] == 0.5
    assert len(benchmark.predictions) == 3
    assert benchmark.overall_score == 0.5
