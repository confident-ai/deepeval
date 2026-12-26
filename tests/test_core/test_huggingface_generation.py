import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from deepeval.dataset import Golden
from deepeval.integrations.hugging_face import utils


class FakeInputIds:
    device = None

    def to(self, device):
        self.device = device
        return self


class FakeTokenizer:
    def __call__(self, prompt, **kwargs):
        self.kwargs = kwargs
        self.input_ids = FakeInputIds()
        return SimpleNamespace(input_ids=self.input_ids)

    def __len__(self):
        return 0

    def decode(self, token_ids, skip_special_tokens):
        return "decoded"


@pytest.fixture
def callback_module(monkeypatch):
    """callback.py loaded against a stub: transformers is optional."""
    transformers = ModuleType("transformers")
    for name in (
        "TrainerCallback",
        "ProgressCallback",
        "Trainer",
        "TrainingArguments",
        "TrainerState",
        "TrainerControl",
    ):
        setattr(transformers, name, type(name, (), {}))
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    spec = importlib.util.spec_from_file_location(
        "deepeval.integrations.hugging_face._callback_under_test",
        Path(utils.__file__).with_name("callback.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "tokenizer_args, expected_kwargs",
    [
        (None, {"return_tensors": "pt"}),
        ({"max_length": 8}, {"return_tensors": "pt", "max_length": 8}),
    ],
)
def test_generate_test_cases_requests_tensors(
    monkeypatch, tokenizer_args, expected_kwargs
):
    monkeypatch.setattr(
        utils, "convert_goldens_to_test_cases", lambda **kwargs: []
    )
    golden = Golden(input="question")
    tokenizer = FakeTokenizer()
    model = SimpleNamespace(device="cuda:1", generate=lambda ids: [ids])

    utils.generate_test_cases(
        model,
        tokenizer,
        tokenizer_args,
        SimpleNamespace(goldens=[golden], alias=None, _alias=None),
    )

    assert tokenizer.kwargs == expected_kwargs
    assert tokenizer.input_ids.device == "cuda:1"
    assert golden.actual_output == "decoded"


# A transformers 5 Trainer has no `tokenizer` attribute, and an older one has
# no `processing_class` attribute.
@pytest.mark.parametrize(
    "attributes",
    [("processing_class",), ("tokenizer",), ("processing_class", "tokenizer")],
    ids=["processing_class", "tokenizer_only", "processing_class_is_none"],
)
def test_callback_reads_the_tokenizer_of_the_trainer(
    callback_module, monkeypatch, attributes
):
    generate_test_cases = Mock(return_value=[])
    monkeypatch.setattr(
        callback_module, "generate_test_cases", generate_test_cases
    )
    tokenizer = FakeTokenizer()
    trainer = SimpleNamespace(
        model=object(),
        args=SimpleNamespace(num_train_epochs=1),
        remove_callback=Mock(),
        **dict.fromkeys(attributes),
    )
    setattr(trainer, attributes[-1], tokenizer)
    callback = callback_module.DeepEvalHuggingFaceCallback(
        trainer=trainer, evaluation_dataset=SimpleNamespace()
    )

    callback.rich_manager = Mock()  # the live display is not started

    callback.on_epoch_end(None, None, SimpleNamespace())

    assert generate_test_cases.call_args.args[1] is tokenizer
