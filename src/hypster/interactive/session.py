from __future__ import annotations

import importlib.util
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from typing import Any, Dict, Generic, Mapping, Optional, TypeVar

from hypster._execution import (
    reject_removed_execution_argument_containers,
    reject_reserved_execution_arguments,
)
from hypster.core import ConfigFunc, ParamsTracker, UnknownPolicy, _run_config, instantiate_with_params
from hypster.explore import ConfigSchema, ParameterInfo, explore
from hypster.hp_calls import NestedValueConflictError
from hypster.utils import copy_containers, normalize_values

from .branch_memory import BranchChoiceMemory

T = TypeVar("T")

INTERACTIVE_PROTOCOL_VERSION = 1

_VIZ_EXTRA_ERROR = (
    "Hypster interactive widgets require the visualization extra. "
    'Install it with `uv add "hypster[viz]"` or `pip install "hypster[viz]"`, '
    "then restart the notebook kernel."
)


def _ensure_viz_extra() -> None:
    if importlib.util.find_spec("anywidget") is None:
        raise RuntimeError(_VIZ_EXTRA_ERROR)


def _parameters(schema: ConfigSchema) -> list[ParameterInfo]:
    parameters: list[ParameterInfo] = []
    for parameter in schema.parameters:
        parameters.extend(_flatten_parameter(parameter))
    return parameters


def _flatten_parameter(parameter: ParameterInfo) -> list[ParameterInfo]:
    if not parameter.is_group():
        return [parameter]

    parameters: list[ParameterInfo] = []
    for child in parameter.children:
        parameters.extend(_flatten_parameter(child))
    return parameters


def _context_for(parameters: list[ParameterInfo], values: Mapping[str, Any], path: str) -> Dict[str, Any]:
    context: Dict[str, Any] = {}
    for parameter in parameters:
        if parameter.path == path:
            return context
        if parameter.path in values:
            context[parameter.path] = values[parameter.path]
    return context


def _listed_choices(parameter: ParameterInfo, value: Any) -> list[Any]:
    choices = value if isinstance(value, list) else [value]
    return [choice for choice in choices if choice in (parameter.options or [])]


@dataclass
class InteractiveError:
    kind: str
    message: str

    def to_dict(self) -> Dict[str, str]:
        return {"kind": self.kind, "message": self.message}


@dataclass
class InteractiveSession(Generic[T]):
    func: ConfigFunc[T]
    values: Optional[Mapping[str, Any]] = None
    execution_kwargs: Optional[Dict[str, Any]] = None
    on_unknown: UnknownPolicy = "raise"
    auto_apply: bool = True

    def __post_init__(self) -> None:
        self._kwargs = dict(self.execution_kwargs or {})
        reject_removed_execution_argument_containers(self._kwargs)
        reject_reserved_execution_arguments(
            "interact()",
            self._kwargs,
            {"return_schema", "return_info"},
            "Rename these execution arguments before using interact().",
        )
        self._draft_values: Dict[str, Any] = {}
        self._applied_values: Dict[str, Any] = {}
        self._params: Dict[str, Any] = {}
        self._schema: ConfigSchema | None = None
        self._baseline_values: Dict[str, Any] = {}
        # Only values the user set, plus every seed value, are the user's: a
        # seed for a branch not yet reachable takes effect when the branch
        # opens, as instantiate() gives it with the same values.
        # Every other draft value is a default (or a fallback forced by a
        # narrowed option list) and is re-derived on each action.
        self._seed_values: Dict[str, Any] = {}
        self._user_values: Dict[str, Any] = {}
        self._picked_options: Dict[str, list[Any]] = {}
        self._value: T
        self._draft_error: InteractiveError | None = None
        self._applied_error: InteractiveError | None = None
        self._memory = BranchChoiceMemory()
        self._initialize(copy_containers(normalize_values(dict(self.values or {}))))

    @property
    def value(self) -> T:
        if self._applied_error is not None:
            raise RuntimeError(self._applied_error.message)
        return self._value

    @property
    def params(self) -> Dict[str, Any]:
        if self._applied_error is not None:
            raise RuntimeError(self._applied_error.message)
        return copy_containers(self._params)

    @property
    def snapshot(self) -> Dict[str, Any]:
        return copy_containers(
            {
                "protocol_version": INTERACTIVE_PROTOCOL_VERSION,
                "schema": self._schema.to_dict() if self._schema is not None else None,
                "draft_values": self._draft_values,
                "applied_values": self._applied_values,
                "selected_params": None if self._applied_error is not None else self._params,
                "mode": {"auto_apply": self.auto_apply},
                "status": self._status(),
                "error": self._snapshot_error(),
            }
        )

    def dispatch(self, action: Mapping[str, Any]) -> Dict[str, Any]:
        protocol_version = action.get("protocol_version")
        if type(protocol_version) is not int or protocol_version != INTERACTIVE_PROTOCOL_VERSION:
            raise ValueError(
                "Interactive protocol version mismatch: "
                f"expected {INTERACTIVE_PROTOCOL_VERSION}, received {protocol_version!r}"
            )

        action_type = action.get("type")
        if action_type == "set_value":
            self._set_value(str(action["path"]), copy_containers(action.get("value")))
            return self.snapshot
        if action_type == "reset":
            self._reset()
            return self.snapshot
        if action_type == "apply":
            self._apply_current_draft()
            return self.snapshot
        raise ValueError(f"Unknown interactive action type: {action_type!r}")

    def _status(self) -> str:
        if self._applied_error is not None:
            return "error"
        if self._draft_error is not None:
            return "draft_error"
        if not self.auto_apply and self._draft_values != self._applied_values:
            return "pending"
        return "applied"

    def _snapshot_error(self) -> Dict[str, str] | None:
        error = self._applied_error or self._draft_error
        return error.to_dict() if error is not None else None

    def _initialize(self, values: Dict[str, Any]) -> None:
        self._seed_values = dict(values)
        self._user_values = dict(self._seed_values)
        schema, selected_values = self._build_values(values)
        parameters = _parameters(schema)
        self._baseline_values = dict(selected_values)
        self._remember_seed_values(parameters, selected_values)
        self._apply(schema, selected_values)

    def _remember_seed_values(self, parameters: list[ParameterInfo], selected_values: Mapping[str, Any]) -> None:
        for parameter in parameters:
            if parameter.path in self._seed_values:
                context = _context_for(parameters, selected_values, parameter.path)
                value = selected_values[parameter.path]
                self._picked_options[parameter.path] = _listed_choices(parameter, value)
                self._memory.remember(parameter, value, context)

    def _set_value(self, path: str, value: Any) -> None:
        if self._schema is None:
            raise RuntimeError("Interactive session has not been initialized")

        current_parameters = _parameters(self._schema)
        current_parameter = next((parameter for parameter in current_parameters if parameter.path == path), None)
        if current_parameter is None:
            # Unreachable path: surface the backend's own unknown-parameter error
            # (CONTEXT.md: the controller must not duplicate backend validation).
            self._explore({**self._draft_values, path: value})
            return  # on_unknown is warn/ignore: nothing reachable to set

        # Values before the edited path cannot depend on it, so they stay as
        # drawn; everything after it is re-derived by _build_values.
        prefix_values: Dict[str, Any] = {}
        for parameter in current_parameters:
            if parameter.path == path:
                prefix_values[path] = value
                break
            if parameter.path in self._draft_values:
                prefix_values[parameter.path] = self._draft_values[parameter.path]
        self._user_values[path] = value
        self._picked_options[path] = _listed_choices(current_parameter, value)
        self._memory.remember(current_parameter, value, _context_for(current_parameters, prefix_values, path))

        try:
            schema, selected_values = self._build_values(prefix_values)
        except Exception as exc:
            self._draft_values = {**self._draft_values, **prefix_values}
            self._draft_error = InteractiveError(kind="exploration", message=str(exc))
            if self.auto_apply:
                self._applied_error = self._draft_error
            return

        self._draft_error = None
        if self.auto_apply:
            try:
                self._apply(schema, selected_values)
            except Exception as exc:
                self._schema = schema
                self._draft_values = dict(selected_values)
                self._applied_values = dict(selected_values)
                self._applied_error = InteractiveError(kind="instantiation", message=str(exc))
            return

        self._schema = schema
        self._draft_values = dict(selected_values)

    def _reset(self) -> None:
        self._memory = BranchChoiceMemory()
        self._picked_options = {}
        self._user_values = dict(self._seed_values)
        try:
            schema, selected_values = self._build_values(dict(self._baseline_values))
        except Exception as exc:
            baseline_values = dict(self._baseline_values)
            self._draft_values = baseline_values
            self._applied_values = baseline_values
            self._draft_error = InteractiveError(kind="exploration", message=str(exc))
            self._applied_error = self._draft_error
            return

        self._remember_seed_values(_parameters(schema), selected_values)
        self._draft_error = None
        self._applied_error = None
        try:
            self._apply(schema, selected_values)
        except Exception as exc:
            self._schema = schema
            self._draft_values = dict(selected_values)
            self._applied_values = dict(selected_values)
            self._applied_error = InteractiveError(kind="instantiation", message=str(exc))

    def _apply_current_draft(self) -> None:
        if self._schema is None:
            raise RuntimeError("Interactive session has not been initialized")
        if self._draft_error is not None:
            return
        try:
            self._apply(self._schema, self._draft_values)
        except Exception as exc:
            self._applied_error = InteractiveError(kind="instantiation", message=str(exc))

    def _build_values(self, pinned_values: Dict[str, Any]) -> tuple[ConfigSchema, Dict[str, Any]]:
        values = dict(pinned_values)
        overruled: set[str] = set()
        while True:
            try:
                schema = self._explore(values)
            except NestedValueConflictError as conflict:
                path = conflict.param_path
                stated_now = path in pinned_values and path in self._user_values
                if path not in values or path in overruled or stated_now:
                    raise
                del values[path]
                overruled.add(path)
                continue
            parameters = _parameters(schema)
            missing = next((parameter for parameter in parameters if parameter.path not in values), None)
            if missing is None:
                return schema, values

            if missing.path in overruled:
                values[missing.path] = missing.selected_value
                continue

            accepts = partial(self._accepts, missing.path, preceding_values=dict(values))
            found, value = self._memory.latest_accepted(
                missing, _context_for(parameters, values, missing.path), accepts
            )
            if found:
                values[missing.path] = value
            elif (
                missing.path in self._user_values
                and self._still_offered(missing, self._user_values[missing.path])
                and accepts(self._user_values[missing.path])
            ):
                # A value the user set survives an upstream edit while it is
                # still compatible. Exact-context branch memory above stays
                # the stronger signal.
                values[missing.path] = self._user_values[missing.path]
            else:
                # Not the user's: take the default as this run computes it, so
                # a default that depends on an upstream choice follows it.
                values[missing.path] = missing.selected_value

    def _still_offered(self, parameter: ParameterInfo, value: Any) -> bool:
        """Whether no choice the user picked from an option list is missing from the current one."""
        picked = self._picked_options.setdefault(parameter.path, _listed_choices(parameter, value))
        return parameter.options is None or all(choice in parameter.options for choice in picked)

    def _accepts(self, path: str, value: Any, preceding_values: Mapping[str, Any]) -> bool:
        """Whether the config takes ``value``: a refused value is never recorded, and a later error is not a refusal."""
        tracker = ParamsTracker()
        with suppress(Exception):
            _run_config(
                self.func,
                values={**preceding_values, path: value},
                kwargs=self._kwargs,
                on_unknown="ignore",
                parameter_tracker=tracker,
            )
        return path in tracker.params

    def _explore(self, values: Dict[str, Any]) -> ConfigSchema:
        schema = explore(
            self.func,
            values=values,
            on_unknown=self.on_unknown,
            return_schema=True,
            **self._kwargs,
        )
        if schema is None:
            raise RuntimeError("explore(..., return_schema=True) did not return a schema")
        return schema

    def _apply(self, schema: ConfigSchema, selected_values: Dict[str, Any]) -> None:
        output = instantiate_with_params(
            self.func,
            values=selected_values,
            on_unknown=self.on_unknown,
            **self._kwargs,
        )

        self._schema = schema
        self._draft_values = dict(selected_values)
        self._applied_values = dict(selected_values)
        self._value = output.value
        self._params = dict(output.params)
        self._draft_error = None
        self._applied_error = None


class InteractiveResult(Generic[T]):
    def __init__(self, session: InteractiveSession[T]):
        self._session = session
        self._views: list[Any] = []

    @property
    def value(self) -> T:
        return self._session.value

    @property
    def params(self) -> Dict[str, Any]:
        return self._session.params

    @property
    def snapshot(self) -> Dict[str, Any]:
        return self._session.snapshot

    def dispatch(self, action: Mapping[str, Any]) -> Dict[str, Any]:
        snapshot = self._session.dispatch(action)
        self._sync_views(snapshot)
        return snapshot

    def interact(self) -> Any:
        from .widget import HypsterInteractWidget

        widget = HypsterInteractWidget(self)
        self._views.append(widget)
        return widget

    def _sync_views(self, snapshot: Dict[str, Any]) -> None:
        for view in self._views:
            view.snapshot = snapshot

    def _ipython_display_(self) -> None:
        from IPython.display import display

        display(self.interact())


def interact(
    func: ConfigFunc[T],
    *,
    values: Optional[Mapping[str, Any]] = None,
    on_unknown: UnknownPolicy = "raise",
    auto_apply: bool = True,
    **kwargs: Any,
) -> InteractiveResult[T]:
    _ensure_viz_extra()
    session: InteractiveSession[T] = InteractiveSession(
        func=func,
        values=values,
        execution_kwargs=kwargs,
        on_unknown=on_unknown,
        auto_apply=auto_apply,
    )
    return InteractiveResult(session)
