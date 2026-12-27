from deepeval.metrics.dag.schema import TaskNodeOutput


def test_task_node_output_coerces_list_to_string():
    headings = ["Intro", "Body", "Conclusion"]

    validated = TaskNodeOutput.model_validate({"output": headings})

    assert isinstance(validated.output, str)
    assert "Intro" in validated.output
    assert "Body" in validated.output
    assert "Conclusion" in validated.output
