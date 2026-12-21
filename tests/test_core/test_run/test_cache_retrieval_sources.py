import pytest

from deepeval.test_case import LLMTestCase, RetrievedContextData
from deepeval.test_run.cache import (
    CachedTestCase,
    TestRunCacheManager as CacheManager,
)


def case(contexts):
    return LLMTestCase(
        input="question", actual_output="answer", retrieval_context=contexts
    )


@pytest.mark.parametrize("to_temp", [False, True])
def test_source_regrouping_invalidates_saved_score(tmp_path, to_temp):
    manager = CacheManager()
    manager.cache_file_name = str(tmp_path / "cache.json")
    manager.temp_cache_file_name = str(tmp_path / "temp-cache.json")
    original = case(
        [
            RetrievedContextData(source="one", context="first chunk"),
            RetrievedContextData(source="one", context="second chunk"),
        ]
    )
    changed = case(
        [
            RetrievedContextData(source="one", context="first chunk"),
            RetrievedContextData(source="two", context="second chunk"),
        ]
    )
    manager.cache_test_case(original, CachedTestCase(), None, to_temp=to_temp)
    if to_temp:
        manager.wrap_up_cached_test_run()
        manager.cached_test_run = None
    assert manager.get_cached_test_case(original, None) is not None
    assert manager.get_cached_test_case(changed, None) is None


def test_sourced_context_is_distinct_from_plain_text(tmp_path):
    manager = CacheManager()
    manager.cache_file_name = str(tmp_path / "cache.json")
    original = case(
        [RetrievedContextData(source="manual", context="same text")]
    )
    manager.cache_test_case(original, CachedTestCase(), None)
    assert manager.get_cached_test_case(case(["same text"]), None) is None
