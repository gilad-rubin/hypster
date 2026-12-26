"""Test parameter validation and error messages."""

from types import MappingProxyType
from typing import Any, Dict

import pytest

import hypster
import hypster.utils
from hypster import HP, instantiate


def test_unknown_parameter_error() -> None:
    """Test error for unknown parameters with suggestions."""

    def config(hp: HP) -> Dict[str, float]:
        lr = hp.float(0.1, name="learning_rate")
        return {"lr": lr}

    # Typo in parameter name
    with pytest.raises(ValueError, match="Did you mean 'learning_rate'"):
        instantiate(config, values={"lerning_rate": 0.05}, on_unknown="raise")


def test_unknown_or_unreachable_parameter_error() -> None:
    """Test error for unknown or conditionally unreachable parameters."""

    def config(hp: HP) -> Dict[str, Any]:
        model_type = hp.select(["logistic", "rf"], name="model_type", default="logistic")

        if model_type == "rf":
            n_trees = hp.int(100, name="n_trees")
            return {"model": "rf", "n_trees": n_trees}
        else:
            penalty = hp.text("l2", name="penalty")
            return {"model": "logistic", "penalty": penalty}

    # Try to set rf parameter when logistic is selected
    # This should fail as unknown or unreachable since n_trees wasn't encountered
    with pytest.raises(ValueError, match=r"Unknown or unreachable parameters:\s*- 'n_trees'"):
        instantiate(config, values={"n_trees": 200}, on_unknown="raise")


def test_type_mismatch_with_context() -> None:
    """Test type mismatch errors include full path context."""

    def optimizer(hp: HP) -> Dict[str, float]:
        lr = hp.float(0.1, name="lr", strict=True)
        return {"lr": lr}

    def config(hp: HP) -> Dict[str, Dict[str, float]]:
        opt = hp.nest(optimizer, name="optimizer")
        return {"optimizer": opt}

    # Integer provided for strict float in nested context
    with pytest.raises(ValueError, match="Parameter 'optimizer.lr': expected float but got int"):
        instantiate(config, values={"optimizer.lr": 1})


def test_bounds_validation_error() -> None:
    """Test bounds validation with helpful messages."""

    def config(hp: HP) -> int:
        return hp.int(50, name="value", min=0, max=100)

    with pytest.raises(ValueError, match="exceeds maximum bound 100"):
        instantiate(config, values={"value": 150})

    with pytest.raises(ValueError, match="below minimum bound 0"):
        instantiate(config, values={"value": -10})


def test_normalize_values_is_public() -> None:
    assert "normalize_values" in hypster.__all__
    assert hypster.normalize_values is hypster.utils.normalize_values


@pytest.mark.parametrize("values", [None, {}, MappingProxyType({}), {"model": {}}])
def test_normalize_values_turns_no_values_into_an_empty_dict(values: Any) -> None:
    assert hypster.normalize_values(values) == {}


def test_normalize_values_returns_a_new_flat_dict() -> None:
    values = {"lr": 0.1, "model.depth": 3}

    normalized = hypster.normalize_values(values)

    assert normalized == values
    assert normalized is not values


def test_normalize_values_flattens_mappings_and_leaves_lists_untouched() -> None:
    layers = [{"size": 8}, {"size": 16}]
    values = {"model": {"encoder": MappingProxyType({"layers": layers})}, "model.head": {"bias": False}, "seed": None}

    normalized = hypster.normalize_values(values)

    assert normalized == {"model.encoder.layers": layers, "model.head.bias": False, "seed": None}
    assert normalized["model.encoder.layers"] is layers
    assert set(values) == {"model", "model.head", "seed"}


@pytest.mark.parametrize(
    ("values", "problem"),
    [
        ([("lr", 0.1)], "expected a dictionary"),
        ("lr", "expected a dictionary"),
        ({"learning-rate": 0.1}, "valid Python identifiers"),
        ({"model..depth": 1}, "valid Python identifiers"),
        ({"model.class": 1}, "Python keyword"),
        ({3: 1}, "must be strings"),
        ({"model": {"encoder.depth": 1}}, "nested values key"),
        ({"model": {3: 1}}, "must be strings"),
        ({"model.depth": 1, "model": {"depth": 1}}, "Duplicate value for 'model.depth'"),
    ],
)
def test_normalize_values_refuses_invalid_values(values: Any, problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        hypster.normalize_values(values)
