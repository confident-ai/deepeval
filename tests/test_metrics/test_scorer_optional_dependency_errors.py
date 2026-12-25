"""Regression tests for missing optional dependencies in ``Scorer``.

``Scorer.rouge_score`` and ``Scorer.sentence_bleu_score`` previously swallowed
import errors (via a bare ``except: pass`` or ``print(...)`` without raising)
and then crashed with ``UnboundLocalError`` or ``NameError`` on the first
reference to the unimported symbols. These tests run completely offline
without installing ``rouge-score`` or ``nltk``.
"""

import builtins
import sys
import types

import pytest

from deepeval.scorer.scorer import Scorer, _UnicodeRougeTokenizer


def _clear_modules(monkeypatch, root_module: str) -> None:
    for name in list(sys.modules):
        if name == root_module or name.startswith(f"{root_module}."):
            monkeypatch.delitem(sys.modules, name, raising=False)


def _block_import(monkeypatch, root_module: str, error: BaseException) -> None:
    """Force imports of ``root_module`` (and its submodules) to raise ``error``."""
    _clear_modules(monkeypatch, root_module)

    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == root_module or name.startswith(f"{root_module}."):
            raise error
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)


def _fake_rouge_modules(captured_calls: list):
    class _FakeScore:
        fmeasure = 0.625

    class _FakeRougeScorer:
        def __init__(self, score_types, tokenizer=None):
            captured_calls.append((list(score_types), tokenizer))
            self.score_types = score_types
            self.tokenizer = tokenizer

        def score(self, target, prediction):
            assert self.tokenizer is not None
            self.tokenizer.tokenize(target)
            self.tokenizer.tokenize(prediction)
            return {st: _FakeScore() for st in self.score_types}

    rouge_scorer = types.ModuleType("rouge_score.rouge_scorer")
    rouge_scorer.RougeScorer = _FakeRougeScorer
    rouge = types.ModuleType("rouge_score")
    rouge.rouge_scorer = rouge_scorer
    return {
        "rouge_score": rouge,
        "rouge_score.rouge_scorer": rouge_scorer,
    }


def _fake_nltk_modules(captured_calls: list):
    class _FakePorterStemmer:
        def stem(self, word: str) -> str:
            return word

    porter = types.ModuleType("nltk.stem.porter")
    porter.PorterStemmer = _FakePorterStemmer
    stem = types.ModuleType("nltk.stem")
    stem.porter = porter

    def _fake_sentence_bleu(refs, pred, weights):
        captured_calls.append((refs, pred, weights))
        return 0.75

    bleu_score = types.ModuleType("nltk.translate.bleu_score")
    bleu_score.sentence_bleu = _fake_sentence_bleu
    translate = types.ModuleType("nltk.translate")
    translate.bleu_score = bleu_score
    tokenize = types.ModuleType("nltk.tokenize")
    tokenize.word_tokenize = lambda text: text.split()
    nltk = types.ModuleType("nltk")
    nltk.stem = stem
    nltk.tokenize = tokenize
    nltk.translate = translate
    return {
        "nltk": nltk,
        "nltk.stem": stem,
        "nltk.stem.porter": porter,
        "nltk.tokenize": tokenize,
        "nltk.translate": translate,
        "nltk.translate.bleu_score": bleu_score,
    }


class TestRougeScoreOptionalDependency:
    @pytest.mark.parametrize(
        "missing_name", ["rouge_score", "rouge_score.rouge_scorer"]
    )
    def test_missing_rouge_score_raises_clear_import_error(
        self, monkeypatch, missing_name
    ):
        err = ModuleNotFoundError(
            f"No module named '{missing_name}'", name=missing_name
        )
        _block_import(monkeypatch, "rouge_score", err)

        with pytest.raises(
            ImportError, match=r"pip install rouge-score"
        ) as exc_info:
            Scorer.rouge_score("the cat sat", "the cat sat", "rouge1")

        assert exc_info.value.__cause__ is err
        assert exc_info.value.name == missing_name

    def test_missing_rouge_score_via_sys_modules_none(self, monkeypatch):
        _clear_modules(monkeypatch, "rouge_score")
        monkeypatch.setitem(sys.modules, "rouge_score", None)

        with pytest.raises(
            ImportError, match=r"pip install rouge-score"
        ) as exc_info:
            Scorer.rouge_score("the cat sat", "the cat sat", "rouge1")

        assert isinstance(exc_info.value.__cause__, ModuleNotFoundError)
        assert exc_info.value.name == "rouge_score"

    @pytest.mark.parametrize("missing_name", ["nltk", "nltk.stem"])
    def test_missing_nltk_during_rouge_import_points_to_nltk(
        self, monkeypatch, missing_name
    ):
        # rouge-score's rouge_scorer.py imports nltk at module import time.
        err = ModuleNotFoundError(
            f"No module named '{missing_name}'", name=missing_name
        )
        _block_import(monkeypatch, "rouge_score", err)

        with pytest.raises(ImportError, match=r"pip install nltk") as exc_info:
            Scorer.rouge_score("the cat sat", "the cat sat", "rouge1")

        assert exc_info.value.__cause__ is err
        assert exc_info.value.name == missing_name

    def test_missing_nltk_imported_inside_rouge_module_via_sys_modules(
        self, monkeypatch
    ):
        # Mirrors rouge-score 0.1.2's rouge_scorer.py executing `import nltk`
        # under real Python import machinery when nltk is unavailable.
        _clear_modules(monkeypatch, "rouge_score")
        _clear_modules(monkeypatch, "nltk")
        monkeypatch.setitem(sys.modules, "nltk", None)

        real_import = builtins.__import__

        def rouge_that_imports_nltk(
            name, globals=None, locals=None, fromlist=(), level=0
        ):
            if name == "rouge_score" and "rouge_scorer" in fromlist:
                __import__("nltk.stem.porter")
            return real_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", rouge_that_imports_nltk)

        with pytest.raises(ImportError, match=r"pip install nltk") as exc_info:
            Scorer.rouge_score("the cat sat", "the cat sat", "rouge1")

        assert isinstance(exc_info.value.__cause__, ModuleNotFoundError)
        assert exc_info.value.name == exc_info.value.__cause__.name
        assert exc_info.value.name == "nltk" or (
            exc_info.value.name is not None
            and exc_info.value.name.startswith("nltk.")
        )

    def test_unrelated_transitive_missing_dep_in_rouge_propagates(
        self, monkeypatch
    ):
        err = ModuleNotFoundError("No module named 'absl'", name="absl")
        _block_import(monkeypatch, "rouge_score", err)

        with pytest.raises(ModuleNotFoundError) as exc_info:
            Scorer.rouge_score("the cat sat", "the cat sat", "rouge1")

        assert exc_info.value is err

    def test_internal_import_error_in_rouge_propagates(self, monkeypatch):
        err = ImportError(
            "cannot import name 'rouge_scorer' from 'rouge_score'",
            name="rouge_score",
        )
        _block_import(monkeypatch, "rouge_score", err)

        with pytest.raises(ImportError) as exc_info:
            Scorer.rouge_score("the cat sat", "the cat sat", "rouge1")

        assert exc_info.value is err

    def test_non_import_error_during_rouge_import_propagates(self, monkeypatch):
        err = RuntimeError("unexpected import failure")
        _block_import(monkeypatch, "rouge_score", err)

        with pytest.raises(RuntimeError, match="unexpected import failure"):
            Scorer.rouge_score("the cat sat", "the cat sat", "rouge1")

    def test_invalid_score_type_raises_value_error_even_without_rouge_score(
        self, monkeypatch
    ):
        _block_import(
            monkeypatch,
            "rouge_score",
            ModuleNotFoundError(
                "No module named 'rouge_score'", name="rouge_score"
            ),
        )

        with pytest.raises(ValueError, match="score_type"):
            Scorer.rouge_score("target", "prediction", "invalid")

    @pytest.mark.parametrize("missing_name", ["nltk", "nltk.stem.porter"])
    def test_missing_nltk_for_rouge_stemmer_raises_clear_import_error(
        self, monkeypatch, missing_name
    ):
        captured = []
        for name, mod in _fake_rouge_modules(captured).items():
            monkeypatch.setitem(sys.modules, name, mod)
        err = ModuleNotFoundError(
            f"No module named '{missing_name}'", name=missing_name
        )
        _block_import(monkeypatch, "nltk", err)

        with pytest.raises(ImportError, match=r"pip install nltk") as exc_info:
            Scorer.rouge_score("running fast", "running fast", "rouge1")

        assert exc_info.value.__cause__ is err
        assert exc_info.value.name == missing_name

    def test_unrelated_transitive_missing_dep_in_rouge_stemmer_propagates(
        self, monkeypatch
    ):
        captured = []
        for name, mod in _fake_rouge_modules(captured).items():
            monkeypatch.setitem(sys.modules, name, mod)
        err = ModuleNotFoundError("No module named 'regex'", name="regex")
        _block_import(monkeypatch, "nltk", err)

        with pytest.raises(ModuleNotFoundError) as exc_info:
            Scorer.rouge_score("running fast", "running fast", "rouge1")

        assert exc_info.value is err

    def test_unicode_rouge_tokenizer_without_stemmer_does_not_import_nltk(
        self, monkeypatch
    ):
        _block_import(
            monkeypatch,
            "nltk",
            ModuleNotFoundError("No module named 'nltk'", name="nltk"),
        )

        tokenizer = _UnicodeRougeTokenizer(use_stemmer=False)
        assert tokenizer.tokenize("Hello, World!") == ["hello", "world"]

    def test_rouge_score_succeeds_with_dependencies_present(self, monkeypatch):
        rouge_calls = []
        nltk_calls = []
        for name, mod in {
            **_fake_rouge_modules(rouge_calls),
            **_fake_nltk_modules(nltk_calls),
        }.items():
            monkeypatch.setitem(sys.modules, name, mod)

        score = Scorer.rouge_score("hello world", "hello world", "rougeL")

        assert score == 0.625
        assert len(rouge_calls) == 1
        assert rouge_calls[0][0] == ["rougeL"]
        assert isinstance(rouge_calls[0][1], _UnicodeRougeTokenizer)


class TestSentenceBleuScoreOptionalDependency:
    @pytest.mark.parametrize(
        "missing_name",
        ["nltk", "nltk.tokenize", "nltk.translate.bleu_score"],
    )
    def test_missing_nltk_raises_clear_import_error_without_printing(
        self, monkeypatch, capsys, missing_name
    ):
        err = ModuleNotFoundError(
            f"No module named '{missing_name}'", name=missing_name
        )
        _block_import(monkeypatch, "nltk", err)

        with pytest.raises(ImportError, match=r"pip install nltk") as exc_info:
            Scorer.sentence_bleu_score("the cat sat", "the cat sat", "bleu1")

        assert exc_info.value.__cause__ is err
        assert exc_info.value.name == missing_name
        assert capsys.readouterr().out == ""

    def test_missing_nltk_via_sys_modules_none(self, monkeypatch, capsys):
        _clear_modules(monkeypatch, "nltk")
        monkeypatch.setitem(sys.modules, "nltk", None)

        with pytest.raises(ImportError, match=r"pip install nltk") as exc_info:
            Scorer.sentence_bleu_score("the cat sat", "the cat sat", "bleu1")

        assert isinstance(exc_info.value.__cause__, ModuleNotFoundError)
        assert exc_info.value.name == exc_info.value.__cause__.name
        assert exc_info.value.name in ("nltk", "nltk.tokenize")
        assert capsys.readouterr().out == ""

    def test_unrelated_transitive_missing_dep_in_bleu_propagates(
        self, monkeypatch, capsys
    ):
        err = ModuleNotFoundError("No module named 'regex'", name="regex")
        _block_import(monkeypatch, "nltk", err)

        with pytest.raises(ModuleNotFoundError) as exc_info:
            Scorer.sentence_bleu_score("the cat sat", "the cat sat", "bleu1")

        assert exc_info.value is err
        assert capsys.readouterr().out == ""

    def test_internal_import_error_in_bleu_propagates(
        self, monkeypatch, capsys
    ):
        err = ImportError(
            "cannot import name 'word_tokenize' from 'nltk.tokenize'",
            name="nltk.tokenize",
        )
        _block_import(monkeypatch, "nltk", err)

        with pytest.raises(ImportError) as exc_info:
            Scorer.sentence_bleu_score("the cat sat", "the cat sat", "bleu1")

        assert exc_info.value is err
        assert capsys.readouterr().out == ""

    def test_invalid_bleu_type_raises_value_error_even_without_nltk(
        self, monkeypatch, capsys
    ):
        _block_import(
            monkeypatch,
            "nltk",
            ModuleNotFoundError("No module named 'nltk'", name="nltk"),
        )

        with pytest.raises(ValueError, match="bleu_type"):
            Scorer.sentence_bleu_score("reference", "prediction", "invalid")

        assert capsys.readouterr().out == ""

    def test_sentence_bleu_score_succeeds_with_nltk_present(self, monkeypatch):
        nltk_calls = []
        for name, mod in _fake_nltk_modules(nltk_calls).items():
            monkeypatch.setitem(sys.modules, name, mod)

        score = Scorer.sentence_bleu_score(
            ["the cat sat", "a cat sat"], "the cat sat", "bleu4"
        )

        assert score == 0.75
        assert nltk_calls == [
            (
                [["the", "cat", "sat"], ["a", "cat", "sat"]],
                ["the", "cat", "sat"],
                (0, 0, 0, 1),
            )
        ]
