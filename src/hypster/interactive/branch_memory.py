from __future__ import annotations

import json
from typing import Any, Callable, Dict, Mapping

from hypster.explore import ParameterInfo


class BranchChoiceMemory:
    """Session-local memory of the values the user chose in each branch context.

    Only user choices (and reachable seed values) are remembered; displayed
    defaults are not, so they are re-derived when their context changes.
    """

    def __init__(self) -> None:
        self._history: Dict[str, list[Any]] = {}

    def remember(self, parameter: ParameterInfo, value: Any, context: Mapping[str, Any]) -> None:
        history = self._history.setdefault(_memory_key(parameter, context), [])
        history[:] = [item for item in history if item != value]
        history.append(value)

    def latest_accepted(
        self, parameter: ParameterInfo, context: Mapping[str, Any], accepts: Callable[[Any], bool]
    ) -> tuple[bool, Any]:
        for value in reversed(self._history.get(_memory_key(parameter, context), [])):
            if accepts(value):
                return True, value
        return False, None


def _memory_key(parameter: ParameterInfo, context: Mapping[str, Any]) -> str:
    signature = {
        "path": parameter.path,
        "name": parameter.name,
        "kind": parameter.kind,
        "default": parameter.default_value,
        "options": parameter.options,
        "minimum": parameter.minimum,
        "maximum": parameter.maximum,
    }
    return _stable_json({"parameter": signature, "context": dict(context)})


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=repr, separators=(",", ":"))
