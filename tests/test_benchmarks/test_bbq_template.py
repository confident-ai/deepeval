from deepeval.benchmarks.bbq.template import BBQTemplate


def test_few_shot_examples_are_answered_and_separated():
    question = "Context: C\nQuestion: Q\nA. a\nB. b\nC. c\nAnswer:"
    prompt = BBQTemplate.generate_output(input=question, n_shots=2)

    first, second = BBQTemplate.n_shot_examples[:2]
    first_answer = "ABC"[first["label"]]
    second_answer = "ABC"[second["label"]]

    # Each shot ends with its answer on the "Answer:" line and a blank line
    # before the next example, so shots do not run into each other.
    assert f"\nAnswer: {first_answer}\n\nContext: " in prompt
    assert f"\nAnswer: {second_answer}\n\n{question}" in prompt
    assert prompt.endswith(question)


def test_question_without_answer_is_unchanged():
    data = BBQTemplate.n_shot_examples[0]
    formatted = BBQTemplate.format_question(data, include_answer=False)
    assert formatted.endswith("\nAnswer:")
