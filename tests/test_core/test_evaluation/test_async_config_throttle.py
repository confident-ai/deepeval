import pytest

from deepeval.evaluate import AsyncConfig


@pytest.mark.parametrize("delay", [float("nan"), float("inf")])
def test_throttle_rejects_nonfinite_delay(delay):
    with pytest.raises(ValueError, match="^'throttle_value' must be finite$"):
        AsyncConfig(throttle_value=delay)


@pytest.mark.parametrize("delay", [-1, -0.25, float("-inf")])
def test_throttle_preserves_negative_delay_error(delay):
    with pytest.raises(
        ValueError, match="^'throttle_value' must be at least 0$"
    ):
        AsyncConfig(throttle_value=delay)


@pytest.mark.parametrize("delay", [0, -0.0, 1, 0.25, 3.5, False, True, 10**309])
def test_throttle_preserves_valid_delay(delay):
    config = AsyncConfig(throttle_value=delay)
    assert config.throttle_value is delay


def test_default_throttle_is_zero():
    assert AsyncConfig().throttle_value == 0
