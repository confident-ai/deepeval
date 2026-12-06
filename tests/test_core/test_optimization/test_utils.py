import random

import pytest

from bencheval.errors import BenchEvalError
from bencheval.optimizer.utils import (
    split_goldens,
    validate_callback,
    validate_instance,
    validate_sequence_of,
)

#################
# split_goldens #
#################


def test_split_goldens_raises_for_negative_pareto_size() -> None:
    goldens = ["g0", "g1"]
    rng = random.Random(0)

    with pytest.raises(ValueError, match="pareto_size must be >= 0"):
        split_goldens(goldens, -1, random_state=rng)


def test_split_goldens_empty_returns_empty_pairs() -> None:
    goldens: list[str] = []
    rng = random.Random(0)

    d_feedback, d_pareto = split_goldens(
        goldens, pareto_size=3, random_state=rng
    )

    assert d_feedback == []
    assert d_pareto == []


def test_split_goldens_single_all_goes_to_pareto() -> None:
    goldens = ["g0"]
    rng = random.Random(0)

    d_feedback, d_pareto = split_goldens(
        goldens, pareto_size=3, random_state=rng
    )

    # With a single example, we can't form a feedback set;
    # everything goes to D_pareto.
    assert d_feedback == []
    assert d_pareto == ["g0"]


def test_split_goldens_zero_pareto_uses_all_for_feedback() -> None:
    goldens = ["g0", "g1", "g2"]
    rng = random.Random(0)

    d_feedback, d_pareto = split_goldens(goldens, 0, random_state=rng)

    assert d_pareto == []
    # feedback keeps original order
    assert d_feedback == goldens


def test_split_goldens_large_pareto_leaves_at_least_one_feedback() -> None:
    goldens = ["g0", "g1", "g2", "g3"]
    rng = random.Random(0)

    d_feedback, d_pareto = split_goldens(goldens, 10, random_state=rng)

    # We always keep at least one example for D_feedback when total >= 2
    assert len(d_pareto) == 3
    assert len(d_feedback) == 1

    # Disjoint and covering the whole set
    assert set(d_feedback).isdisjoint(d_pareto)
    combined = d_feedback + d_pareto
    assert sorted(combined, key=lambda g: goldens.index(g)) == goldens


def test_split_goldens_deterministic_and_disjoint_with_fixed_seed() -> None:
    goldens = [f"g{i}" for i in range(10)]

    rng1 = random.Random(1234)
    d_feedback1, d_pareto1 = split_goldens(
        goldens, pareto_size=3, random_state=rng1
    )

    rng2 = random.Random(1234)
    d_feedback2, d_pareto2 = split_goldens(
        goldens, pareto_size=3, random_state=rng2
    )

    # determinism
    assert d_feedback1 == d_feedback2
    assert d_pareto1 == d_pareto2

    # correct sizes
    assert len(d_pareto1) == 3
    assert len(d_feedback1) == len(goldens) - 3

    # disjoint and covering the whole set
    assert set(d_feedback1).isdisjoint(d_pareto1)
    combined = d_feedback1 + d_pareto1
    assert sorted(combined, key=lambda g: goldens.index(g)) == goldens


#####################
# validate_callback #
#####################


def test_validate_callback_raises_when_missing() -> None:
    with pytest.raises(BenchEvalError) as excinfo:
        validate_callback(
            component="PromptOptimizer",
            model_callback=None,
        )

    msg = str(excinfo.value)
    assert "requires a `model_callback`" in msg


def test_validate_callback_returns_same_callable() -> None:
    def cb(**_kwargs):
        return "ok"

    result = validate_callback(
        component="PromptOptimizer",
        model_callback=cb,
    )

    assert result is cb


######################
# validate_instance  #
######################


def test_validate_instance_accepts_expected_type():
    value = "hello"

    result = validate_instance(
        component="MyComponent",
        param_name="param",
        value=value,
        expected_types=str,
    )

    # returns original value on success
    assert result is value


def test_validate_instance_accepts_tuple_of_expected_types():
    class A:
        pass

    class B:
        pass

    a = A()

    result = validate_instance(
        component="MyComponent",
        param_name="param",
        value=a,
        expected_types=(A, B),
    )

    assert result is a


def test_validate_instance_allows_none_when_flag_set():
    result = validate_instance(
        component="MyComponent",
        param_name="param",
        value=None,
        expected_types=str,
        allow_none=True,
    )

    assert result is None


def test_validate_instance_raises_for_wrong_type():
    with pytest.raises(BenchEvalError) as excinfo:
        validate_instance(
            component="MyComponent",
            param_name="param",
            value=123,
            expected_types=str,
        )

    msg = str(excinfo.value)
    assert "MyComponent expected `param` to be an instance of str" in msg
    assert "but received 'int' instead." in msg


########################
# validate_sequence_of #
########################


def test_validate_sequence_of_accepts_list_of_expected_type():
    items = [1, 2, 3]

    result = validate_sequence_of(
        component="MyComponent",
        param_name="items",
        value=items,
        expected_item_types=int,
    )

    # returns original container
    assert result is items


def test_validate_sequence_of_accepts_tuple_when_allowed():
    items = (1, 2, 3)

    result = validate_sequence_of(
        component="MyComponent",
        param_name="items",
        value=items,
        expected_item_types=int,
        sequence_types=(list, tuple),
    )

    assert result is items


def test_validate_sequence_of_allows_none_when_flag_set():
    result = validate_sequence_of(
        component="MyComponent",
        param_name="items",
        value=None,
        expected_item_types=int,
        allow_none=True,
    )

    assert result is None


def test_validate_sequence_of_rejects_none_without_allow():
    with pytest.raises(BenchEvalError) as excinfo:
        validate_sequence_of(
            component="MyComponent",
            param_name="goldens",
            value=None,
            expected_item_types=int,
        )

    msg = str(excinfo.value)
    # default sequence_types=(list, tuple)
    assert "MyComponent expected `goldens` to be a list or tuple of int" in msg
    assert "but received None instead." in msg


def test_validate_sequence_of_rejects_wrong_sequence_type():
    items = {1, 2, 3}  # set instead of list/tuple

    with pytest.raises(BenchEvalError) as excinfo:
        validate_sequence_of(
            component="MyComponent",
            param_name="items",
            value=items,
            expected_item_types=int,
        )

    msg = str(excinfo.value)
    assert "MyComponent expected `items` to be a list or tuple" in msg
    assert "but received 'set' instead." in msg


def test_validate_sequence_of_rejects_wrong_item_type():
    items = [1, "bad", 3]

    with pytest.raises(BenchEvalError) as excinfo:
        validate_sequence_of(
            component="MyComponent",
            param_name="items",
            value=items,
            expected_item_types=int,
        )

    msg = str(excinfo.value)
    assert (
        "MyComponent expected all elements of `items` to be instances of int"
        in msg
    )
    assert "element at index 1 has type 'str'." in msg
