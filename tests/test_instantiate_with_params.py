from __future__ import annotations

import json
from typing import Any, Dict

import pytest

from hypster import HP, Leaf, Rule, SchemaField, field, instantiate, instantiate_with_params


def test_instantiate_with_params_returns_value_and_replayable_selected_params() -> None:
    def openai(hp: HP) -> Dict[str, Any]:
        return {
            "model": hp.select(["gpt-4o-mini", "gpt-4.1"], name="model", default="gpt-4o-mini"),
            "temperature": hp.float(0.2, name="temperature", min=0.0, max=2.0),
        }

    def config(hp: HP) -> Dict[str, Any]:
        provider = hp.select(["gemini", "openai"], name="provider", default="gemini")
        if provider == "openai":
            llm = hp.nest(openai, name="openai")
        else:
            llm = {"model": hp.select(["flash-lite", "pro"], name="model", default="flash-lite")}
        return {"provider": provider, "llm": llm}

    output = instantiate_with_params(config, values={"provider": "openai", "openai.temperature": 0.7})

    assert output.value == {
        "provider": "openai",
        "llm": {"model": "gpt-4o-mini", "temperature": 0.7},
    }
    assert output.params == {
        "provider": "openai",
        "openai.model": "gpt-4o-mini",
        "openai.temperature": 0.7,
    }
    assert instantiate(config, values=output.params) == output.value


def test_instantiate_with_params_forwards_execution_kwargs_without_recording_them() -> None:
    def config(hp: HP, multiplier: int) -> Dict[str, int]:
        base = hp.int(10, name="base")
        return {"result": base * multiplier}

    output = instantiate_with_params(config, multiplier=4)

    assert output.value == {"result": 40}
    assert output.params == {"base": 10}


def test_instantiate_with_params_validates_on_unknown_before_execution() -> None:
    calls = []

    def config(hp: HP) -> Dict[str, int]:
        calls.append("executed")
        return {"x": hp.int(1, name="x")}

    with pytest.raises(ValueError, match="on_unknown must be one of"):
        instantiate_with_params(config, on_unknown="silent")

    assert calls == []


def test_instantiate_with_params_observes_rich_parameter_events_without_changing_params() -> None:
    class RichTracker:
        def __init__(self) -> None:
            self.events: list[Dict[str, Any]] = []

        def record_parameter(self, **event: Any) -> None:
            self.events.append(event)

    def config(hp: HP) -> int:
        return hp.select(
            [3, 8],
            name="top_k",
            default=3,
            options_only=True,
            metadata={"owner": "retrieval"},
        )

    tracker = RichTracker()
    output = instantiate_with_params(config, values={"top_k": 8}, tracker=tracker)

    assert output.value == 8
    assert output.params == {"top_k": 8}
    assert tracker.events == [
        {
            "path": "top_k",
            "name": "top_k",
            "kind": "select",
            "default_value": 3,
            "selected_value": 8,
            "options": [3, 8],
            "minimum": None,
            "maximum": None,
            "description": None,
            "metadata": {"owner": "retrieval"},
        }
    ]


def _rule_default() -> list:
    return [Rule(when=Leaf("tier", "in", ["gold"]), then={"tags": ["short"]})]


def _schema_default() -> list:
    return [SchemaField(key="status", value_type="enum", possible_values=["paid", "unpaid"])]


MUTATIONS = [
    pytest.param(lambda hp, d: hp.multi_int(d, name="p"), [1], lambda v: v.append(2), id="multi_int"),
    pytest.param(lambda hp, d: hp.multi_float(d, name="p"), [1.5], lambda v: v.append(2.5), id="multi_float"),
    pytest.param(lambda hp, d: hp.multi_text(d, name="p"), ["a"], lambda v: v.append("b"), id="multi_text"),
    pytest.param(lambda hp, d: hp.multi_bool(d, name="p"), [True], lambda v: v.clear(), id="multi_bool"),
    pytest.param(
        lambda hp, d: hp.multi_select(["s", "r"], default=d, options_only=True, name="p"),
        ["s"],
        lambda v: v.append("always"),
        id="multi_select-list",
    ),
    pytest.param(
        lambda hp, d: hp.multi_select({"s": [1], "r": [2]}, default=d, name="p"),
        ["s"],
        lambda v: v.append("always"),
        id="multi_select-dict",
    ),
    pytest.param(
        lambda hp, d: hp.rules(when=[], then=field.text(name="tags"), default=d, name="p"),
        _rule_default(),
        lambda v: v[0].then["tags"].append("long"),
        id="rules-payload",
    ),
    pytest.param(
        lambda hp, d: hp.rules(when=[], then=field.text(name="tags"), default=d, name="p"),
        _rule_default(),
        lambda v: v[0].when.value.append("silver"),
        id="rules-condition",
    ),
    pytest.param(
        lambda hp, d: hp.schema(default=d, name="p"),
        _schema_default(),
        lambda v: v[0].possible_values.append("overdue"),
        id="schema",
    ),
]


@pytest.mark.parametrize("declare, default, mutate", MUTATIONS)
def test_changing_a_returned_value_leaves_params_default_and_values_alone(declare: Any, default: Any, mutate: Any):
    def untouched(hp: HP) -> Any:
        return declare(hp, default)

    def mutating(hp: HP) -> Any:
        value = declare(hp, default)
        mutate(value)
        return value

    clean = instantiate_with_params(untouched)
    expected = json.dumps(clean.params)

    first = instantiate_with_params(mutating)
    values = json.loads(expected)
    replay = instantiate_with_params(mutating, values=values)

    assert first.value != clean.value
    assert first.value == replay.value
    assert json.dumps(first.params) == json.dumps(replay.params) == json.dumps(values) == expected
    assert json.dumps(instantiate_with_params(untouched).params) == expected


def test_a_recorded_event_shares_no_list_with_the_config_or_another_tracker():
    class MutatingTracker:
        def record_parameter(self, *, selected_value: Any, **event: Any) -> None:
            self.default_value = event["default_value"]
            selected_value.append(99)

    shared_default = [1, 2]

    def config(hp: HP) -> list[int]:
        return hp.multi_int(shared_default, name="p")

    tracker = MutatingTracker()
    output = instantiate_with_params(config, tracker=tracker)
    shared_default.append(3)

    assert output.value == [1, 2]
    assert output.params == {"p": [1, 2]}
    assert tracker.default_value == [1, 2]
