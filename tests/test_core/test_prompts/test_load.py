import json
import pytest
import os
import tempfile
from deepeval.prompt.api import PromptMessage, PromptType
from deepeval.prompt.prompt import Prompt


class TestPromptLoad:

    def test_load_plain_text_file(self):
        prompt = Prompt()
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as temp_file:
            temp_file.write("You are a helpful assistant.")
            temp_file_path = temp_file.name

        try:
            prompt.load(temp_file_path)
            assert (
                prompt.alias == os.path.basename(temp_file_path).split(".")[0]
            )
            assert prompt.text_template == "You are a helpful assistant."
        finally:
            os.unlink(temp_file_path)

    def test_load_json_list_format(self):
        prompt = Prompt()
        json_content = """[
  {
    "role": "system",
    "content": "You are a helpful assistant."
  },
  {
    "role": "user",
    "content": "Hello, how are you?"
  }
]"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as temp_file:
            temp_file.write(json_content)
            temp_file_path = temp_file.name

        try:
            prompt.load(temp_file_path)
            assert (
                prompt.alias == os.path.basename(temp_file_path).split(".")[0]
            )
            assert prompt.messages_template is not None
            assert len(prompt.messages_template) == 2
            assert prompt.messages_template[0].role == "system"
            assert (
                prompt.messages_template[0].content
                == "You are a helpful assistant."
            )
            assert prompt.messages_template[1].role == "user"
            assert prompt.messages_template[1].content == "Hello, how are you?"
        finally:
            os.unlink(temp_file_path)

    def test_load_json_list_format_txt_extension(self):
        prompt = Prompt()
        json_content = """[
  {
    "role": "system",
    "content": "You are a helpful assistant."
  },
  {
    "role": "user",
    "content": "Hello, how are you?"
  }
]"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as temp_file:
            temp_file.write(json_content)
            temp_file_path = temp_file.name

        try:
            prompt.load(temp_file_path)
            assert (
                prompt.alias == os.path.basename(temp_file_path).split(".")[0]
            )
            assert prompt.messages_template is not None
            assert len(prompt.messages_template) == 2
        finally:
            os.unlink(temp_file_path)

    def test_load_json_dict_format_with_correct_key(self):
        prompt = Prompt()
        json_content = """{
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful assistant."
    },
    {
      "role": "user",
      "content": "Hello, how are you?"
    }
  ]
}"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as temp_file:
            temp_file.write(json_content)
            temp_file_path = temp_file.name

        try:
            prompt.load(temp_file_path, messages_key="messages")
            assert (
                prompt.alias == os.path.basename(temp_file_path).split(".")[0]
            )
            assert prompt.messages_template is not None
            assert len(prompt.messages_template) == 2
            assert prompt.messages_template[0].role == "system"
            assert prompt.messages_template[1].role == "user"
        finally:
            os.unlink(temp_file_path)

    def test_load_json_dict_format_without_messages_key_raises_error(self):
        prompt = Prompt()
        json_content = """{
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful assistant."
    }
  ]
}"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as temp_file:
            temp_file.write(json_content)
            temp_file_path = temp_file.name

        try:
            with pytest.raises(
                ValueError,
                match="messages `key` must be provided if file is a dictionary",
            ):
                prompt.load(temp_file_path)
        finally:
            os.unlink(temp_file_path)

    def test_load_json_dict_format_with_wrong_key(self):
        prompt = Prompt()
        json_content = """{
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful assistant."
    }
  ]
}"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as temp_file:
            temp_file.write(json_content)
            temp_file_path = temp_file.name

        try:
            with pytest.raises(KeyError):
                prompt.load(temp_file_path, messages_key="wrong_key")
        finally:
            os.unlink(temp_file_path)

    def test_load_unsupported_file_extension(self):
        prompt = Prompt()
        with tempfile.NamedTemporaryFile(
            suffix=".py", delete=False
        ) as temp_file:
            temp_file.write(b"print('hello')")
            temp_file_path = temp_file.name
        try:
            with pytest.raises(
                ValueError, match="Only .json and .txt files are supported"
            ):
                prompt.load(temp_file_path)
        finally:
            os.unlink(temp_file_path)

    def test_load_invalid_json_falls_back_to_text(self):
        prompt = Prompt()
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as temp_file:
            temp_file.write("This is not valid JSON content")
            temp_file_path = temp_file.name
        try:
            prompt.load(temp_file_path)
            assert (
                prompt.alias == os.path.basename(temp_file_path).split(".")[0]
            )
            assert prompt.text_template == "This is not valid JSON content"
        finally:
            os.unlink(temp_file_path)

    @pytest.mark.parametrize(
        "messages",
        [
            '[{"invalid": "structure"}]',
            '[{"role": "assistant", "tool_calls": []}]',
            '[{"role": "user", "tool_calls": [{"id":"1","name":"lookup"}]}]',
        ],
    )
    def test_load_malformed_messages_falls_back_to_text(self, messages):
        prompt = Prompt()
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as temp_file:
            temp_file.write(messages)
            temp_file_path = temp_file.name
        try:
            prompt.load(temp_file_path)
            assert (
                prompt.alias == os.path.basename(temp_file_path).split(".")[0]
            )
            assert prompt.text_template == messages
        finally:
            os.unlink(temp_file_path)

    def test_load_sets_correct_alias_from_filename(self):
        prompt = Prompt()
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as temp_file:
            temp_file.write("You are a helpful assistant.")
            temp_file_path = temp_file.name

        try:
            prompt.load(temp_file_path)
            assert (
                prompt.alias == os.path.basename(temp_file_path).split(".")[0]
            )
        finally:
            os.unlink(temp_file_path)

    def test_load_dict_with_custom_messages_key(self):
        prompt = Prompt()
        json_content = (
            '{"custom_messages": [{"role": "system", "content": "Test"}]}'
        )
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as temp_file:
            temp_file.write(json_content)
            temp_file_path = temp_file.name

        try:
            prompt.load(temp_file_path, messages_key="custom_messages")
            assert hasattr(prompt, "messages_template")
            assert len(prompt.messages_template) == 1
            assert prompt.messages_template[0].role == "system"
            assert prompt.messages_template[0].content == "Test"
        finally:
            os.unlink(temp_file_path)

    def test_load_text_then_interpolate(self, tmp_path):
        file_path = tmp_path / "greeting.txt"
        file_path.write_text("Hello, {name}!", encoding="utf-8")
        prompt = Prompt()

        prompt.load(str(file_path))

        assert prompt.type == PromptType.TEXT
        assert prompt.messages_template is None
        assert prompt.interpolate(name="Ada") == "Hello, Ada!"

    def test_load_json_messages_then_interpolate(self, tmp_path):
        file_path = tmp_path / "greeting.json"
        messages = [{"role": "user", "content": "Hello, {name}!"}]
        file_path.write_text(json.dumps(messages), encoding="utf-8")
        prompt = Prompt()

        prompt.load(str(file_path))

        assert prompt.type == PromptType.LIST
        assert prompt.text_template is None
        assert prompt.interpolate(name="Ada") == [
            {"role": "user", "content": "Hello, Ada!"}
        ]

    @pytest.mark.parametrize("content", [{}, {"content": None}])
    def test_load_assistant_tool_call_without_content(self, tmp_path, content):
        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "lookup", "arguments": '{"id": 1}'},
        }
        reply = {"role": "tool", "tool_call_id": "call_1", "content": "Ada"}
        messages = [
            {"role": "user", "content": "Look up {name}"},
            {"role": "assistant", "tool_calls": [call], **content},
            reply,
        ]
        file_path = tmp_path / "lookup.json"
        file_path.write_text(json.dumps(messages), encoding="utf-8")
        prompt = Prompt()

        prompt.load(str(file_path))

        assert prompt.type == PromptType.LIST
        assert prompt.interpolate(name="Ada") == [
            {"role": "user", "content": "Look up Ada"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            reply,
        ]

    def test_load_json_dict_with_messages_key_then_interpolate(self, tmp_path):
        file_path = tmp_path / "greeting.json"
        data = {"messages": [{"role": "user", "content": "Hello, {name}!"}]}
        file_path.write_text(json.dumps(data), encoding="utf-8")
        prompt = Prompt(text_template="Previous text")

        prompt.load(str(file_path), messages_key="messages")

        assert prompt.type == PromptType.LIST
        assert prompt.text_template is None
        assert prompt.interpolate(name="Ada") == [
            {"role": "user", "content": "Hello, Ada!"}
        ]

    def test_load_text_replaces_messages(self, tmp_path):
        file_path = tmp_path / "greeting.txt"
        file_path.write_text("Hello, {name}!", encoding="utf-8")
        prompt = Prompt(
            messages_template=[
                PromptMessage(role="user", content="Previous message")
            ]
        )
        assert prompt.type == PromptType.LIST

        prompt.load(str(file_path))

        assert prompt.type == PromptType.TEXT
        assert prompt.messages_template is None
        assert prompt.interpolate(name="Ada") == "Hello, Ada!"
