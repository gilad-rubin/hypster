"""Tests for hp.schema() and SchemaField."""

import json
from dataclasses import replace

import pytest

import hypster
import hypster.schema_field
from hypster import SchemaField, instantiate_with_params
from hypster.explore import explore


def _make_fields():
    return [
        SchemaField(key="invoice_number", value_type="text", label="Invoice Number"),
        SchemaField(key="total_amount", value_type="number", unit="USD"),
        SchemaField(
            key="status",
            value_type="enum",
            possible_values=["paid", "unpaid", "overdue"],
            description="Payment status of the invoice.",
        ),
        SchemaField(key="due_date", value_type="date"),
    ]


# --- hp.schema() values ---


def test_schema_returns_list_of_schema_field_objects():
    def config(hp):
        return hp.schema(name="extraction_fields", default=_make_fields())

    from hypster.core import instantiate

    result = instantiate(config)
    assert isinstance(result, list)
    assert len(result) == 4
    assert all(isinstance(f, SchemaField) for f in result)
    assert result[0].key == "invoice_number"
    assert result[2].possible_values == ["paid", "unpaid", "overdue"]


def test_schema_empty_default():
    def config(hp):
        return hp.schema(name="extraction_fields")

    from hypster.core import instantiate

    result = instantiate(config)
    assert result == []


def test_schema_override_changes_constructed_value():
    """Overriding via values= must change the constructed value, not just recorded params."""

    def config(hp):
        return hp.schema(name="fields", default=[SchemaField(key="a", value_type="text")])

    from hypster.core import instantiate

    out = instantiate(config, values={"fields": [{"key": "b", "value_type": "enum", "possible_values": ["x"]}]})
    assert out[0].key == "b" and out[0].possible_values == ["x"]
    assert isinstance(out[0], SchemaField)


def test_schema_rejects_non_field_items():
    def config(hp):
        return hp.schema(name="fields", default=[42])

    from hypster.core import instantiate

    with pytest.raises(ValueError, match="expected a SchemaField or dict"):
        instantiate(config)


# --- params logging and replay ---


def test_schema_params_are_json_safe_and_replay_byte_identically():
    def config(hp):
        return hp.schema(name="extraction_fields", default=_make_fields())

    run = instantiate_with_params(config)
    serialized = json.dumps(run.params, sort_keys=True)

    replay = instantiate_with_params(config, values=json.loads(serialized))
    assert replay.value == run.value
    assert json.dumps(replay.params, sort_keys=True) == serialized


# --- explore() schema ---


def test_schema_explore_kind_is_schema():
    def config(hp):
        hp.schema(name="extraction_fields", default=_make_fields())

    schema = explore(config, return_schema=True)
    assert schema is not None
    param = schema.parameters[0]
    assert param.kind == "schema"


def test_schema_explore_metadata_has_schema_fields():
    def config(hp):
        hp.schema(name="extraction_fields", default=_make_fields())

    schema = explore(config, return_schema=True)
    assert schema is not None
    param = schema.parameters[0]
    metadata = param.metadata
    assert metadata is not None
    assert "schema_fields" in metadata
    assert len(metadata["schema_fields"]) == 4
    assert metadata["schema_fields"][0]["key"] == "invoice_number"
    assert metadata["schema_fields"][2]["possible_values"] == ["paid", "unpaid", "overdue"]


# --- SchemaField.to_json_schema() ---


def test_to_json_schema_text():
    assert SchemaField(key="title", value_type="text").to_json_schema() == {"type": "string"}


def test_to_json_schema_enum():
    prop = SchemaField(key="status", value_type="enum", possible_values=["paid", "unpaid"]).to_json_schema()
    assert prop == {"type": "string", "enum": ["paid", "unpaid"]}


def test_to_json_schema_number():
    assert SchemaField(key="total", value_type="number").to_json_schema() == {"type": "number"}


def test_to_json_schema_date():
    assert SchemaField(key="due", value_type="date").to_json_schema() == {"type": "string", "format": "date"}


def test_to_json_schema_multi_valued_wraps_in_array():
    prop = SchemaField(key="tags", value_type="text", multi_valued=True).to_json_schema()
    assert prop == {"type": "array", "items": {"type": "string"}}


def test_to_json_schema_includes_description():
    prop = SchemaField(key="dose", value_type="number", description="Dose in mg.").to_json_schema()
    assert prop == {"type": "number", "description": "Dose in mg."}


# --- SchemaField dict round-trip ---


def test_schema_field_dict_round_trip():
    original = SchemaField(
        key="status",
        value_type="enum",
        description="Payment status.",
        label="Status",
        multi_valued=True,
        possible_values=["paid", "unpaid"],
        unit="n/a",
    )
    assert SchemaField.from_dict(original.to_dict()) == original


def test_schema_field_to_dict_omits_defaults():
    assert SchemaField(key="title", value_type="text").to_dict() == {"key": "title", "value_type": "text"}


# --- SchemaField.required (PRD 0027: requiredness lives ON the field) ---


def test_schema_field_required_defaults_false():
    assert SchemaField(key="title", value_type="text").required is False


def test_schema_field_required_round_trips_through_dict():
    field = SchemaField(key="station", value_type="enum", possible_values=["a", "b"], required=True)
    assert field.to_dict()["required"] is True
    assert SchemaField.from_dict(field.to_dict()) == field
    # And the default stays out of the dict, so existing pins are byte-stable.
    assert "required" not in SchemaField(key="tags", value_type="text").to_dict()


# --- SchemaField.may_be_empty: an explicit empty value is valid only where declared ---

EMPTY_VALUES = [None, "", "   "]
EMPTY_LISTS = [[], ()]
DUE = SchemaField(key="due", value_type="date")


@pytest.mark.parametrize("empty", EMPTY_VALUES)
def test_a_field_that_may_be_empty_accepts_an_explicit_empty_value(empty):
    field = SchemaField(key="district", value_type="enum", possible_values=["North", "South"], may_be_empty=True)
    assert field.check(empty) is None


@pytest.mark.parametrize("empty", EMPTY_VALUES)
def test_a_field_that_may_not_be_empty_refuses_an_explicit_empty_value_by_name(empty):
    field = SchemaField(key="district", value_type="enum", possible_values=["North", "South"])
    assert field.check(empty) == "district: may not be empty"


@pytest.mark.parametrize("empty", [*EMPTY_VALUES, *EMPTY_LISTS])
def test_an_empty_list_is_an_empty_value_of_a_multi_valued_field(empty):
    field = SchemaField(key="tags", value_type="enum", possible_values=["a", "b"], multi_valued=True)
    assert field.check(empty) == "tags: may not be empty"
    assert replace(field, may_be_empty=True).check(empty) is None


@pytest.mark.parametrize("may_be_empty", [True, False])
@pytest.mark.parametrize("value_type", ["text", "enum", "number", "date"])
@pytest.mark.parametrize("value", [*EMPTY_LISTS, ["a"], ("a", "b")])
def test_a_single_valued_field_refuses_any_list_whether_or_not_it_may_be_empty(value, value_type, may_be_empty):
    field = SchemaField(key="status", value_type=value_type, may_be_empty=may_be_empty)
    assert field.check(value) == f"status: expected one value, got {value!r}"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (SchemaField(key="title", value_type="text"), "Sepsis protocol"),
        (SchemaField(key="dose", value_type="number"), 2.5),
        (SchemaField(key="dose", value_type="number"), 3),
        (SchemaField(key="valid_from", value_type="date"), "2026-11-08"),
        (SchemaField(key="status", value_type="enum", possible_values=["paid", "unpaid"]), "paid"),
        (SchemaField(key="status", value_type="enum"), "anything"),
        (SchemaField(key="tags", value_type="text", multi_valued=True), ["a", "b"]),
    ],
)
def test_a_filled_value_that_fits_is_accepted(field, value):
    assert field.check(value) is None


@pytest.mark.parametrize(
    ("field", "value", "problem"),
    [
        (SchemaField(key="dose", value_type="number"), "2", "dose: expected a number, got '2'"),
        (SchemaField(key="dose", value_type="number"), True, "dose: expected a number, got True"),
        (SchemaField(key="dose", value_type="number"), float("nan"), "dose: expected a number, got nan"),
        (SchemaField(key="title", value_type="text"), 7, "title: expected text, got 7"),
        (DUE, "08/11/2026", "due: expected a date (YYYY-MM-DD), got '08/11/2026'"),
        (DUE, "2026-02-30", "due: expected a date (YYYY-MM-DD), got '2026-02-30'"),
        (
            SchemaField(key="status", value_type="enum", possible_values=["paid", "unpaid"]),
            "late",
            "status: 'late' is not one of paid, unpaid",
        ),
        (SchemaField(key="tags", value_type="text", multi_valued=True), "a", "tags: expected a list, got 'a'"),
        (SchemaField(key="tags", value_type="text", multi_valued=True), ["a", 3], "tags: expected text, got 3"),
    ],
)
def test_a_wrong_value_is_refused_by_name_whether_or_not_the_field_may_be_empty(field, value, problem):
    assert field.check(value) == problem
    assert SchemaField(**{**field.__dict__, "may_be_empty": True}).check(value) == problem


def test_may_be_empty_defaults_false_and_stays_out_of_the_dict():
    field = SchemaField(key="title", value_type="text")
    assert field.may_be_empty is False
    assert "may_be_empty" not in field.to_dict()


def test_may_be_empty_round_trips_through_dict_and_the_explore_form():
    field = SchemaField(key="district", value_type="enum", possible_values=["North"], may_be_empty=True)
    assert field.to_dict()["may_be_empty"] is True
    assert SchemaField.from_dict(field.to_dict()) == field

    def config(hp):
        hp.schema(name="fields", default=[field])

    schema = explore(config, return_schema=True)
    assert schema.parameters[0].metadata["schema_fields"][0]["may_be_empty"] is True


def test_may_be_empty_from_values_is_validated():
    def config(hp):
        return hp.schema(name="fields")

    from hypster.core import instantiate

    out = instantiate(config, values={"fields": [{"key": "d", "value_type": "text", "may_be_empty": True}]})
    assert out[0].may_be_empty is True
    with pytest.raises(ValueError, match="d: may_be_empty must be true or false, got 'yes'"):
        instantiate(config, values={"fields": [{"key": "d", "value_type": "text", "may_be_empty": "yes"}]})


def test_to_json_schema_may_be_empty_admits_null():
    prop = SchemaField(
        key="district", value_type="enum", possible_values=["North"], description="The district.", may_be_empty=True
    ).to_json_schema()
    assert prop == {"anyOf": [{"type": "string", "enum": ["North"]}, {"type": "null"}], "description": "The district."}


def test_is_empty_is_public():
    assert "is_empty" in hypster.__all__
    assert hypster.is_empty is hypster.schema_field.is_empty


@pytest.mark.parametrize("value", [None, "", " ", "\n\t ", [], ()])
def test_is_empty_accepts_the_schema_empty_values(value):
    assert hypster.is_empty(value) is True


@pytest.mark.parametrize("value", [0, 0.0, False, {}, set(), frozenset(), b"", "0", " a ", [None], [""], (None,), [[]]])
def test_is_empty_refuses_every_other_value(value):
    assert hypster.is_empty(value) is False
