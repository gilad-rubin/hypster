from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from hypster.rules import Leaf

DEFAULT_OPERATORS: dict[str, list[str]] = {
    "select": ["=", "!=", "in", "not_in"],
    "multi_select": ["in", "not_in"],
    "bool": ["is"],
    "multi_bool": ["in"],
    "int": [">", "<", "=", "!="],
    "multi_int": ["in", "contains"],
    "float": [">", "<", "=", "!="],
    "multi_float": ["in", "contains"],
    "text": ["=", "contains"],
    "multi_text": ["in", "contains"],
}


@dataclass(frozen=True)
class FieldSpec:
    type: str
    name: str | None = None
    description: str | None = None
    options: tuple[Any, ...] | None = None
    multiline: bool = False
    operators: tuple[str, ...] = ()

    def eq(self, value: Any) -> Leaf:
        return self._leaf("=", value)

    def neq(self, value: Any) -> Leaf:
        return self._leaf("!=", value)

    def is_in(self, values: list | tuple | dict[str, str]) -> Leaf:
        """Match any of ``values``: a list, or a reference such as ``{"ref": "user.region"}``."""
        return self._leaf("in", _membership_operand(values))

    def not_in(self, values: list | tuple | dict[str, str]) -> Leaf:
        """Match none of ``values``: a list, or a reference such as ``{"ref": "user.region"}``."""
        return self._leaf("not_in", _membership_operand(values))

    def is_true(self) -> Leaf:
        return self._leaf("is", True)

    def is_false(self) -> Leaf:
        return self._leaf("is", False)

    def gt(self, value: Any) -> Leaf:
        return self._leaf(">", value)

    def lt(self, value: Any) -> Leaf:
        return self._leaf("<", value)

    def contains(self, value: Any) -> Leaf:
        return self._leaf("contains", value)

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"type": self.type}
        if self.name is not None:
            result["name"] = self.name
        if self.description is not None:
            result["description"] = self.description
        if self.options is not None:
            result["options"] = list(self.options)
        if self.multiline:
            result["multiline"] = True
        result["operators"] = list(self.operators)
        return result

    def _require_name(self) -> str:
        if self.name is None:
            raise ValueError("FieldSpec must have a name to build conditions")
        return self.name

    def _leaf(self, operator: str, value: Any) -> Leaf:
        # A spec with a declared operator vocabulary refuses conditions outside it;
        # a spec with no vocabulary (operators=()) stays unrestricted, and raw
        # Leaf(...) construction remains the deliberate escape hatch.
        if self.operators and operator not in self.operators:
            raise ValueError(
                f"Operator {operator!r} is not valid for a {self.type!r} field (allowed: {', '.join(self.operators)})"
            )
        return Leaf(self._require_name(), operator, value)


def _membership_operand(values: Any) -> Any:
    if isinstance(values, Mapping):
        if set(values) == {"ref"} and isinstance(values["ref"], str):
            return dict(values)
    elif not isinstance(values, (str, bytes)):
        return list(values)
    raise TypeError(f'expected a list of values or a reference {{"ref": "<path>"}}, got {values!r}')


def resolve_then_spec(then: Any) -> FieldSpec | list[FieldSpec]:
    """Validate the ``then`` payload spec(s) for hp.rules()."""
    if isinstance(then, FieldSpec):
        if then.name is None:
            raise ValueError("then FieldSpec must have a name, e.g. field.text(name='prompt', multiline=True)")
        return then
    if isinstance(then, list):
        for i, item in enumerate(then):
            if not isinstance(item, FieldSpec):
                raise TypeError(f"then[{i}]: expected a FieldSpec, got {type(item).__name__}")
            if item.name is None:
                raise ValueError(f"then[{i}]: FieldSpec must have a name")
        return then
    raise TypeError(
        f"then must be a FieldSpec (e.g. field.text(name='prompt', multiline=True)), got {type(then).__name__}"
    )


def _make_spec(
    type_name: str, *, name: str | None, description: str | None, options: tuple | None = None, multiline: bool = False
) -> FieldSpec:
    ops = tuple(DEFAULT_OPERATORS.get(type_name, []))
    return FieldSpec(
        type=type_name, name=name, description=description, options=options, multiline=multiline, operators=ops
    )
