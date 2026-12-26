"""Test configuration composition via hp.nest."""

import json
from typing import Any, Callable, Dict, List

import pytest

from hypster import HP, HPCallError, Rule, SchemaField, UnknownPolicy, field, instantiate, instantiate_with_params
from hypster.explore import explore

UNKNOWN_POLICIES: List[UnknownPolicy] = ["raise", "warn", "ignore"]
CONFLICT = "conflicts with hp.nest(values=...). Remove the caller value or move the default into the child."
STATION = field.select(["north", "south"], name="station")
ACTION = field.select(["include", "exclude"], name="action")


class EventSpy:
    def __init__(self) -> None:
        self.nests: List[str] = []
        self.parameters: List[str] = []

    def record_nest(self, *, path: str, **event: Any) -> None:
        self.nests.append(path)

    def record_parameter(self, *, path: str, **event: Any) -> None:
        self.parameters.append(path)


def _pinned(leaf: Callable[[HP], Any], pin: Any) -> Callable[[HP], Any]:
    def child(hp: HP) -> Any:
        return leaf(hp)

    def parent(hp: HP) -> Any:
        return hp.nest(child, name="child", values={"x": pin})

    return parent


def _rules(hp: HP) -> Any:
    return hp.rules(when=[STATION], then=ACTION, name="x")


def test_basic_nesting() -> None:
    """Test basic nested configuration."""

    def child(hp: HP) -> Dict[str, int]:
        x = hp.int(10, name="x")
        return {"x": x}

    def parent(hp: HP) -> Dict[str, Any]:
        child_result = hp.nest(child, name="child")
        y = hp.int(20, name="y")
        return {"child": child_result, "y": y}

    result = instantiate(parent)
    assert result == {"child": {"x": 10}, "y": 20}

    # Override nested value with dot notation
    result = instantiate(parent, values={"child.x": 15})
    assert result == {"child": {"x": 15}, "y": 20}


def test_nest_with_args_kwargs() -> None:
    """Test passing args and kwargs to nested configs."""

    def child(hp: HP, multiplier: int, offset: int = 0) -> int:
        base = hp.int(5, name="base")
        return base * multiplier + offset

    def parent(hp: HP) -> Dict[str, int]:
        result1 = hp.nest(child, name="calc1", multiplier=2)
        result2 = hp.nest(child, name="calc2", multiplier=3, offset=10)
        return {"calc1": result1, "calc2": result2}

    result = instantiate(parent)
    assert result == {"calc1": 10, "calc2": 25}  # 5*2=10, 5*3+10=25


def test_conditional_nesting() -> None:
    """Test conditional nesting based on parameter."""

    def model_a(hp: HP) -> Dict[str, Any]:
        return {"type": "A", "param": hp.int(1, name="param")}

    def model_b(hp: HP) -> Dict[str, Any]:
        return {"type": "B", "param": hp.float(2.0, name="param")}

    def config(hp: HP) -> Dict[str, Any]:
        model_type = hp.select(["a", "b"], name="model_type", default="a")

        if model_type == "a":
            model = hp.nest(model_a, name="model")
        else:
            model = hp.nest(model_b, name="model")

        return {"model": model}

    result = instantiate(config)
    assert result == {"model": {"type": "A", "param": 1}}

    result = instantiate(config, values={"model_type": "b", "model.param": 3.0})
    assert result == {"model": {"type": "B", "param": 3.0}}


def test_duplicate_dotted_and_nested_values_raise() -> None:
    """Test that one parameter path cannot be provided in both values forms."""

    def child(hp: HP) -> Dict[str, int]:
        x = hp.int(10, name="x")
        y = hp.int(20, name="y")
        return {"x": x, "y": y}

    def parent(hp: HP) -> Dict[str, int]:
        return hp.nest(child, name="child")

    with pytest.raises(ValueError) as exc_info:
        instantiate(
            parent,
            values={
                "child.x": 100,
                "child": {"x": 100},
            },
        )

    assert "Duplicate value for 'child.x'" in str(exc_info.value)
    assert "dotted key 'child.x'" in str(exc_info.value)
    assert "nested dict 'child' -> 'x'" in str(exc_info.value)
    assert "Use only one form" in str(exc_info.value)


def test_nested_values_keys_must_be_identifier_segments() -> None:
    def child(hp: HP) -> Dict[str, int]:
        return {"x": hp.int(10, name="x")}

    def parent(hp: HP) -> Dict[str, int]:
        return hp.nest(child, name="child")

    with pytest.raises(ValueError, match="nested values key"):
        instantiate(parent, values={"child": {"x.y": 100}})


def test_nested_scope_value_is_not_a_parameter_leaf() -> None:
    def child(hp: HP) -> Dict[str, int]:
        return {"x": hp.int(10, name="x")}

    def parent(hp: HP) -> Dict[str, int]:
        return hp.nest(child, name="child")

    with pytest.raises(ValueError, match="Unknown or unreachable parameters"):
        instantiate(parent, values={"child": 123})

    with pytest.raises(ValueError, match="Unknown or unreachable parameters"):
        instantiate_with_params(parent, values={"child": 123})

    with pytest.raises(ValueError, match="Unknown or unreachable parameters"):
        explore(parent, values={"child": 123}, return_schema=True)


def test_explicit_nested_values_raise_for_unknown_child_parameters() -> None:
    def child(hp: HP) -> Dict[str, int]:
        return {"x": hp.int(10, name="x")}

    def parent(hp: HP) -> Dict[str, int]:
        return hp.nest(child, name="child", values={"typo": 100})

    with pytest.raises(ValueError, match="Unknown or unreachable parameters"):
        instantiate(parent)

    with pytest.raises(ValueError, match="Unknown or unreachable parameters"):
        explore(parent, return_schema=True)


def test_nest_metadata_appears_on_group_node() -> None:
    """Metadata passed to hp.nest lands on the group ParameterInfo in the explored schema."""

    def child(hp: HP) -> Dict[str, int]:
        return {"x": hp.int(10, name="x")}

    def parent(hp: HP) -> Dict[str, int]:
        return hp.nest(child, name="child", metadata={"ui": True})

    info = explore(parent, return_schema=True)

    assert info is not None
    group = info.parameters[0]
    assert group.is_group()
    assert group.metadata == {"ui": True}


def test_nest_metadata_changes_the_explored_schema() -> None:
    """Falsifier: two different metadata dicts must produce two different schema outputs."""

    def child(hp: HP) -> Dict[str, int]:
        return {"x": hp.int(10, name="x")}

    def parent(hp: HP, nest_metadata: Dict[str, Any]) -> Dict[str, int]:
        return hp.nest(child, name="child", metadata=nest_metadata)

    schema_a = explore(parent, return_schema=True, nest_metadata={"ui": "wizard"})
    schema_b = explore(parent, return_schema=True, nest_metadata={"ui": "sidebar"})

    assert schema_a is not None and schema_b is not None
    group_a = schema_a.to_dict()["parameters"][0]
    group_b = schema_b.to_dict()["parameters"][0]
    assert group_a["metadata"] == {"ui": "wizard"}
    assert group_b["metadata"] == {"ui": "sidebar"}
    assert group_a["metadata"] != group_b["metadata"]


def test_nest_without_metadata_leaves_group_metadata_unset() -> None:
    def child(hp: HP) -> Dict[str, int]:
        return {"x": hp.int(10, name="x")}

    def parent(hp: HP) -> Dict[str, int]:
        return hp.nest(child, name="child")

    info = explore(parent, return_schema=True)

    assert info is not None
    group = info.parameters[0]
    assert group.is_group()
    assert group.metadata is None
    assert "metadata" not in info.to_dict()["parameters"][0]


def test_nest_metadata_must_be_json_compatible() -> None:
    def child(hp: HP) -> Dict[str, int]:
        return {"x": hp.int(10, name="x")}

    def parent(hp: HP) -> Dict[str, int]:
        return hp.nest(child, name="child", metadata={"editor": object()})

    with pytest.raises(ValueError, match=r"metadata\['editor'\] must be JSON-compatible"):
        explore(parent, return_schema=True)

    with pytest.raises(ValueError, match=r"metadata\['editor'\] must be JSON-compatible"):
        instantiate(parent)


def test_nest_metadata_does_not_affect_selected_params_or_replay() -> None:
    def child(hp: HP) -> Dict[str, int]:
        return {"x": hp.int(10, name="x")}

    def parent_plain(hp: HP) -> Dict[str, int]:
        return hp.nest(child, name="child")

    def parent_with_metadata(hp: HP) -> Dict[str, int]:
        return hp.nest(child, name="child", metadata={"ui": True})

    plain = instantiate_with_params(parent_plain)
    with_metadata = instantiate_with_params(parent_with_metadata)

    assert with_metadata.params == plain.params
    assert with_metadata.value == plain.value
    assert instantiate(parent_with_metadata, values=with_metadata.params) == with_metadata.value


@pytest.mark.parametrize("on_unknown", UNKNOWN_POLICIES)
@pytest.mark.parametrize("values", [{"child.x": 7654}, {"child": {"x": 7654}}], ids=["dotted", "nested"])
def test_nest_refuses_a_caller_value_that_contradicts_a_pin(values: Dict[str, Any], on_unknown: UnknownPolicy) -> None:
    runs: List[str] = []

    def child(hp: HP) -> int:
        runs.append("child")
        return hp.int(1, name="x")

    def parent(hp: HP) -> int:
        return hp.nest(child, name="child", values={"x": 4321})

    spy = EventSpy()
    with pytest.raises(HPCallError) as exc_info:
        instantiate_with_params(parent, values=values, on_unknown=on_unknown, tracker=spy)

    assert str(exc_info.value) == f"Parameter 'child.x': {CONFLICT}"
    assert runs == ["child"]
    assert spy.parameters == []

    with pytest.raises(HPCallError, match=r"^Parameter 'child\.x': conflicts"):
        instantiate(parent, values=values, on_unknown=on_unknown)
    with pytest.raises(HPCallError, match=r"^Parameter 'child\.x': conflicts"):
        explore(parent, values=values, on_unknown=on_unknown, return_schema=True)


@pytest.mark.parametrize(
    ("leaf", "pin", "stated"),
    [
        pytest.param(lambda hp: hp.bool(True, name="x"), False, True, id="false-pin"),
        pytest.param(lambda hp: hp.int(5, name="x"), 0, 1, id="zero-pin"),
        pytest.param(lambda hp: hp.int(5, name="x", allow_none=True), None, 0, id="none-pin"),
        pytest.param(lambda hp: hp.int(5, name="x", allow_none=True), 0, None, id="none-stated"),
        pytest.param(lambda hp: hp.text("a", name="x"), "", " ", id="text"),
        pytest.param(lambda hp: hp.float(0.5, name="x"), 1, 1.5, id="float"),
        pytest.param(lambda hp: hp.select({"a": [1], "b": [1]}, name="x"), "a", "b", id="select-key"),
        pytest.param(lambda hp: hp.select([1, True], name="x"), 1, True, id="select-bool-is-not-int"),
        pytest.param(lambda hp: hp.multi_int([], name="x"), [1, 2], [2, 1], id="multi-order"),
        pytest.param(lambda hp: hp.multi_text(["a"], name="x"), [], ["a"], id="multi-empty-pin"),
        pytest.param(lambda hp: hp.multi_select({"a": 1, "b": 1}, name="x"), ["a"], ["b"], id="multi-select-keys"),
        pytest.param(_rules, [STATION.eq("north").then("include")], [STATION.eq("south").then("include")], id="rules"),
        pytest.param(
            lambda hp: hp.schema(name="x"),
            [SchemaField(key="a", value_type="text")],
            [{"key": "a", "value_type": "text", "required": True}],
            id="schema",
        ),
    ],
)
def test_nest_refuses_a_different_statement_of_every_kind(leaf: Callable[[HP], Any], pin: Any, stated: Any) -> None:
    with pytest.raises(HPCallError) as exc_info:
        instantiate(_pinned(leaf, pin), values={"child.x": stated})

    assert str(exc_info.value) == f"Parameter 'child.x': {CONFLICT}"


@pytest.mark.parametrize(
    ("leaf", "pin", "stated", "expected"),
    [
        pytest.param(lambda hp: hp.bool(True, name="x"), False, False, False, id="false"),
        pytest.param(lambda hp: hp.int(5, name="x", allow_none=True), None, None, None, id="none"),
        pytest.param(lambda hp: hp.int(5, name="x"), 0, 0.0, 0, id="int-coercion"),
        pytest.param(lambda hp: hp.float(0.5, name="x"), 1.0, 1, 1.0, id="float-coercion"),
        pytest.param(lambda hp: hp.select({"a": [1], "b": [2]}, name="x"), "b", "b", [2], id="select-key"),
        pytest.param(lambda hp: hp.multi_int([], name="x"), [1, 2], [1.0, 2.0], [1, 2], id="multi-coercion"),
        pytest.param(
            _rules,
            [STATION.eq("north").then("include")],
            [STATION.eq("north").then("include").to_dict()],
            [Rule(when=STATION.eq("north"), then="include")],
            id="rules",
        ),
        pytest.param(
            lambda hp: hp.schema(name="x"),
            [SchemaField(key="a", value_type="text")],
            [{"key": "a", "value_type": "text", "label": "", "required": False}],
            [SchemaField(key="a", value_type="text")],
            id="schema",
        ),
    ],
)
def test_nest_accepts_a_caller_value_that_matches_the_pin(
    leaf: Callable[[HP], Any], pin: Any, stated: Any, expected: Any
) -> None:
    spy = EventSpy()
    out = instantiate_with_params(_pinned(leaf, pin), values={"child.x": stated}, tracker=spy)

    assert out.value == expected
    assert type(out.value) is type(expected)
    assert spy.nests == ["child"]
    assert spy.parameters == ["child.x"]


def test_nest_accepts_a_matching_nan() -> None:
    parent = _pinned(lambda hp: hp.float(0.5, name="x"), float("nan"))

    out = instantiate(parent, values={"child.x": float("nan")})

    assert out != out


@pytest.mark.parametrize(
    ("leaf", "pin", "stated", "problem"),
    [
        pytest.param(
            lambda hp: hp.int(1, name="x", strict=True), 1, 1.0, "expected int but got float", id="strict-int"
        ),
        pytest.param(
            lambda hp: hp.float(1.0, name="x", strict=True), 1.0, 1, "expected float but got int", id="strict-float"
        ),
        pytest.param(lambda hp: hp.int(1, name="x"), 1, True, "expected int but got bool", id="bool-for-int"),
        pytest.param(lambda hp: hp.int(1, name="x", max=5), 1, 9, "exceeds maximum bound 5", id="bounds"),
        pytest.param(lambda hp: hp.int(1, name="x"), 1, None, "None is only allowed", id="none"),
        pytest.param(
            lambda hp: hp.select(["a"], name="x", options_only=True), "a", "z", "not in allowed options", id="options"
        ),
        pytest.param(lambda hp: hp.multi_int([], name="x"), [1], 1, "expected list", id="list"),
    ],
)
def test_an_invalid_caller_value_beside_a_pin_keeps_its_validation_error(
    leaf: Callable[[HP], Any], pin: Any, stated: Any, problem: str
) -> None:
    with pytest.raises(ValueError, match=problem):
        instantiate(_pinned(leaf, pin), values={"child.x": stated})


def _three_levels(outer_pins: Dict[str, Any], inner_pins: Dict[str, Any]) -> Callable[[HP], Any]:
    def leaf(hp: HP) -> Dict[str, int]:
        return {"x": hp.int(1, name="x"), "y": hp.int(2, name="y")}

    def middle(hp: HP) -> Any:
        return hp.nest(leaf, name="leaf", values=inner_pins)

    def top(hp: HP) -> Any:
        return hp.nest(middle, name="middle", values=outer_pins)

    return top


@pytest.mark.parametrize(
    ("outer_pins", "inner_pins", "values"),
    [
        pytest.param({"leaf.x": 5}, {}, {"middle.leaf.x": 6}, id="caller-against-outer-pin"),
        pytest.param({"leaf": {"x": 5}}, {}, {"middle": {"leaf": {"x": 6}}}, id="caller-against-outer-pin-nested"),
        pytest.param({}, {"x": 5}, {"middle.leaf.x": 6}, id="caller-against-inner-pin"),
        pytest.param({"leaf.x": 5}, {"x": 6}, {}, id="outer-pin-against-inner-pin"),
        pytest.param({"leaf.x": 5}, {"x": 5}, {"middle.leaf.x": 6}, id="caller-against-both"),
        pytest.param({"leaf.x": 5}, {"x": 6}, {"middle.leaf.x": 6}, id="outer-pin-against-the-rest"),
    ],
)
@pytest.mark.parametrize("on_unknown", UNKNOWN_POLICIES)
def test_nest_refuses_a_contradiction_through_deeper_nests(
    outer_pins: Dict[str, Any], inner_pins: Dict[str, Any], values: Dict[str, Any], on_unknown: UnknownPolicy
) -> None:
    with pytest.raises(HPCallError) as exc_info:
        instantiate(_three_levels(outer_pins, inner_pins), values=values, on_unknown=on_unknown)

    assert str(exc_info.value) == f"Parameter 'middle.leaf.x': {CONFLICT}"


def test_nest_combines_matching_and_disjoint_statements_through_deeper_nests() -> None:
    config = _three_levels({"leaf.x": 5}, {"x": 5})

    assert instantiate(config) == {"x": 5, "y": 2}
    assert instantiate(config, values={"middle.leaf.x": 5, "middle.leaf.y": 9}) == {"x": 5, "y": 9}


def test_selected_params_replay_over_pins_after_a_json_round_trip() -> None:
    def child(hp: HP) -> Dict[str, Any]:
        return {
            "off": hp.bool(True, name="off"),
            "limit": hp.int(5, name="limit", allow_none=True),
            "size": hp.select({"small": {"layers": 2}, "large": {"layers": 4}}, name="size"),
            "weights": hp.multi_float([0.5], name="weights"),
            "rules": hp.rules(when=[STATION], then=ACTION, name="rules"),
            "fields": hp.schema(name="fields"),
            "free": hp.text("default", name="free"),
        }

    def parent(hp: HP) -> Any:
        pins = {
            "off": False,
            "limit": None,
            "size": "large",
            "weights": [1, 2.5],
            "rules": [STATION.is_in(("north", "south")).then("include")],
            "fields": [SchemaField(key="a", value_type="enum", possible_values=["p", "q"])],
        }
        return hp.nest(child, name="child", values=pins)

    first = instantiate_with_params(parent, values={"child.free": "mine"})
    spy = EventSpy()
    replay = instantiate_with_params(parent, values=json.loads(json.dumps(first.params)), tracker=spy)

    assert replay.value == first.value
    assert replay.params == first.params
    assert spy.nests == ["child"]
    assert spy.parameters == list(first.params)


@pytest.mark.parametrize("on_unknown", UNKNOWN_POLICIES)
@pytest.mark.parametrize("values", [{}, {"child.typo": 3}, {"child.typo": 4}], ids=["alone", "same", "different"])
def test_an_unused_pin_is_an_error_under_every_policy(values: Dict[str, Any], on_unknown: UnknownPolicy) -> None:
    def child(hp: HP) -> int:
        return hp.int(1, name="x")

    def parent(hp: HP) -> int:
        return hp.nest(child, name="child", values={"typo": 3})

    with pytest.raises(ValueError, match=r"Unknown or unreachable parameters:\s*- 'child\.typo'"):
        instantiate(parent, values=values, on_unknown=on_unknown)
