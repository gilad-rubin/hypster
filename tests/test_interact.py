from __future__ import annotations

from typing import Any, Dict

import pytest

from hypster import HP, And, HPCallError, Leaf, Rule, field, instantiate_with_params, interact


def test_interact_requires_viz_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    def config(hp: HP) -> Dict[str, int]:
        return {"count": hp.int(1, name="count", min=1, max=5)}

    monkeypatch.setattr("hypster.interactive.session.importlib.util.find_spec", lambda name: None)

    with pytest.raises(RuntimeError, match=r"hypster\[viz\]"):
        interact(config)


def test_interact_returns_live_result_matching_instantiate_with_params() -> None:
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

    result = interact(config, values={"provider": "openai", "openai.temperature": 0.7})
    expected = instantiate_with_params(config, values={"provider": "openai", "openai.temperature": 0.7})

    assert result.value == expected.value
    assert result.params == expected.params

    params = result.params
    params["provider"] = "gemini"

    assert result.params == expected.params


def test_interactive_protocol_v1_snapshot_and_action_change_python_state() -> None:
    def config(hp: HP) -> Dict[str, int]:
        return {"count": hp.int(1, name="count", min=1, max=5)}

    result = interact(config)

    assert result.snapshot["protocol_version"] == 1

    snapshot = result.dispatch({"protocol_version": 1, "type": "set_value", "path": "count", "value": 4})

    assert snapshot["protocol_version"] == 1
    assert result.params == {"count": 4}


@pytest.mark.parametrize("version", [None, True, 0, 2, "1"])
def test_interactive_protocol_rejects_missing_or_mismatched_action_without_mutation(
    version: object,
) -> None:
    def config(hp: HP) -> Dict[str, int]:
        return {"count": hp.int(1, name="count", min=1, max=5)}

    result = interact(config)
    action: Dict[str, object] = {"type": "set_value", "path": "count", "value": 4}
    if version is not None:
        action["protocol_version"] = version

    before_snapshot = result.snapshot

    with pytest.raises(ValueError, match="Interactive protocol version mismatch"):
        result.dispatch(action)

    assert result.snapshot == before_snapshot
    assert result.value == {"count": 1}
    assert result.params == {"count": 1}


def test_interact_forwards_execution_kwargs_to_exploration_and_instantiation() -> None:
    def config(hp: HP, multiplier: int) -> Dict[str, int]:
        base = hp.int(2, name="base")
        return {"result": base * multiplier}

    result = interact(config, multiplier=5)

    assert result.value == {"result": 10}
    assert result.params == {"base": 2}


def test_interact_rejects_schema_control_execution_kwargs() -> None:
    calls = []

    def config(hp: HP, **execution_kwargs: object) -> Dict[str, int]:
        calls.append(execution_kwargs)
        return {"base": hp.int(2, name="base")}

    with pytest.raises(TypeError, match=r"interact\(\) reserves return_schema="):
        interact(config, return_schema=True)

    with pytest.raises(TypeError, match=r"interact\(\) reserves return_info="):
        interact(config, return_info=True)

    assert calls == []


def test_interact_action_updates_value_and_params() -> None:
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

    result = interact(config)

    snapshot = result.dispatch({"protocol_version": 1, "type": "set_value", "path": "provider", "value": "openai"})

    assert result.value == {
        "provider": "openai",
        "llm": {"model": "gpt-4o-mini", "temperature": 0.2},
    }
    assert result.params == {
        "provider": "openai",
        "openai.model": "gpt-4o-mini",
        "openai.temperature": 0.2,
    }
    assert snapshot["draft_values"] == result.params


def test_interact_remembers_latest_compatible_branch_choice() -> None:
    def config(hp: HP) -> Dict[str, str]:
        provider = hp.select(["openai", "gemini"], name="provider", default="openai")
        if provider == "gemini":
            model = hp.select(["flash-lite", "pro"], name="model", default="flash-lite")
        else:
            model = hp.select(["gpt-4o-mini", "gpt-4.1"], name="model", default="gpt-4o-mini")
        return {"provider": provider, "model": model}

    result = interact(config)

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "provider", "value": "gemini"})
    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "model", "value": "pro"})
    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "provider", "value": "openai"})
    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "provider", "value": "gemini"})

    assert result.value == {"provider": "gemini", "model": "pro"}
    assert result.params == {"provider": "gemini", "model": "pro"}


def test_interact_carries_into_unvisited_branch_then_restores_context_memory() -> None:
    def config(hp: HP) -> Dict[str, Any]:
        mode = hp.select(["a", "b"], name="mode", default="a")
        if mode == "a":
            n = hp.int(0, name="n", min=0, max=10)
        else:
            n = hp.int(0, name="n", min=0, max=10)
        return {"mode": mode, "n": n}

    result = interact(config)

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "n", "value": 7})
    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "mode", "value": "b"})

    # No memory under the b-context yet, but the value the user set is still
    # shape-compatible, so it carries across the upstream edit.
    assert result.params == {"mode": "b", "n": 7}

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "n", "value": 3})
    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "mode", "value": "a"})

    assert result.params == {"mode": "a", "n": 7}

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "mode", "value": "b"})

    assert result.params == {"mode": "b", "n": 3}


def test_interact_updates_same_path_numeric_bounds_by_branch_context() -> None:
    def config(hp: HP) -> Dict[str, int]:
        a = hp.select([2, 3], name="a", default=3)
        if a == 2:
            n = hp.int(0, name="n", min=0, max=3)
        else:
            n = hp.int(0, name="n", min=0, max=10)
        return {"a": a, "n": n}

    result = interact(config)

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "n", "value": 8})
    snapshot = result.dispatch({"protocol_version": 1, "type": "set_value", "path": "a", "value": 2})
    n_parameter = snapshot["schema"]["parameters"][1]

    assert snapshot["status"] == "applied"
    assert n_parameter["minimum"] == 0
    assert n_parameter["maximum"] == 3
    assert result.params == {"a": 2, "n": 0}

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "n", "value": 2})
    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "a", "value": 3})

    assert result.params == {"a": 3, "n": 8}

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "a", "value": 2})

    assert result.params == {"a": 2, "n": 2}


def test_interact_reset_restores_baseline_and_clears_later_branch_memory() -> None:
    def config(hp: HP) -> Dict[str, str]:
        provider = hp.select(["openai", "gemini"], name="provider", default="openai")
        if provider == "gemini":
            model = hp.select(["flash-lite", "pro"], name="model", default="flash-lite")
        else:
            model = hp.select(["gpt-4o-mini", "gpt-4.1"], name="model", default="gpt-4o-mini")
        return {"provider": provider, "model": model}

    result = interact(config)

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "provider", "value": "gemini"})
    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "model", "value": "pro"})
    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "provider", "value": "openai"})

    snapshot = result.dispatch({"protocol_version": 1, "type": "reset"})

    assert result.value == {"provider": "openai", "model": "gpt-4o-mini"}
    assert snapshot["selected_params"] == {"provider": "openai", "model": "gpt-4o-mini"}

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "provider", "value": "gemini"})

    assert result.value == {"provider": "gemini", "model": "flash-lite"}


def test_interact_manual_apply_keeps_value_on_last_applied_state_until_apply() -> None:
    def config(hp: HP) -> Dict[str, int]:
        return {"count": hp.int(1, name="count", min=1, max=5)}

    result = interact(config, auto_apply=False)

    snapshot = result.dispatch({"protocol_version": 1, "type": "set_value", "path": "count", "value": 3})

    assert result.value == {"count": 1}
    assert result.params == {"count": 1}
    assert snapshot["draft_values"] == {"count": 3}
    assert snapshot["applied_values"] == {"count": 1}
    assert snapshot["status"] == "pending"

    snapshot = result.dispatch({"protocol_version": 1, "type": "apply"})

    assert result.value == {"count": 3}
    assert result.params == {"count": 3}
    assert snapshot["status"] == "applied"


def test_interact_manual_apply_preserves_sibling_drafts_after_exploration_error() -> None:
    def config(hp: HP) -> Dict[str, int]:
        return {
            "count": hp.int(1, name="count", min=1, max=5),
            "width": hp.int(2, name="width", min=1, max=5),
        }

    result = interact(config, auto_apply=False)

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "width", "value": 4})
    snapshot = result.dispatch({"protocol_version": 1, "type": "set_value", "path": "count", "value": 9})

    assert snapshot["status"] == "draft_error"
    assert snapshot["draft_values"] == {"count": 9, "width": 4}
    assert result.value == {"count": 1, "width": 2}


def test_interact_immediate_apply_exposes_errors_until_fixed() -> None:
    def config(hp: HP) -> Dict[str, int]:
        return {"count": hp.int(1, name="count", min=1, max=5)}

    result = interact(config)

    snapshot = result.dispatch({"protocol_version": 1, "type": "set_value", "path": "count", "value": 9})

    assert snapshot["status"] == "error"
    assert snapshot["error"]["kind"] == "exploration"
    assert "exceeds maximum bound" in snapshot["error"]["message"]
    assert snapshot["draft_values"] == {"count": 9}
    assert snapshot["applied_values"] == {"count": 1}
    assert snapshot["selected_params"] is None
    with pytest.raises(RuntimeError, match="exceeds maximum bound"):
        result.value
    with pytest.raises(RuntimeError, match="exceeds maximum bound"):
        result.params

    snapshot = result.dispatch({"protocol_version": 1, "type": "set_value", "path": "count", "value": 4})

    assert snapshot["status"] == "applied"
    assert snapshot["error"] is None
    assert result.value == {"count": 4}
    assert result.params == {"count": 4}


def test_interact_reset_reports_errors_without_stale_value() -> None:
    state = {"fail": False}

    def config(hp: HP) -> Dict[str, int]:
        count = hp.int(1, name="count", min=1, max=5)
        if state["fail"]:
            raise RuntimeError("reset failed")
        return {"count": count}

    result = interact(config)
    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "count", "value": 3})

    state["fail"] = True
    snapshot = result.dispatch({"protocol_version": 1, "type": "reset"})

    assert snapshot["status"] == "error"
    assert snapshot["error"] == {"kind": "exploration", "message": "reset failed"}
    assert snapshot["selected_params"] is None
    with pytest.raises(RuntimeError, match="reset failed"):
        result.value


def test_interact_upstream_edit_preserves_independent_downstream_values() -> None:
    """Editing one parameter must not reset unrelated later parameters.

    Regression: a session seeded with non-default values (values=...) lost
    every parameter after the edited path — text prompts collapsed to "" and
    rules to [] — because re-derivation only consulted exact-context branch
    memory before falling back to schema defaults."""

    def config(hp: HP) -> Dict[str, Any]:
        top_k = hp.int(30, name="top_k", min=1, max=100)
        system_prompt = hp.text("", name="system_prompt")
        use_citations = hp.bool(False, name="use_citations")
        return {"top_k": top_k, "system_prompt": system_prompt, "use_citations": use_citations}

    result = interact(
        config,
        values={"system_prompt": "seeded prompt", "use_citations": True},
    )

    assert result.params == {"top_k": 30, "system_prompt": "seeded prompt", "use_citations": True}

    snapshot = result.dispatch({"protocol_version": 1, "type": "set_value", "path": "top_k", "value": 25})

    assert snapshot["status"] == "applied"
    assert result.params == {"top_k": 25, "system_prompt": "seeded prompt", "use_citations": True}
    assert snapshot["draft_values"]["system_prompt"] == "seeded prompt"
    assert snapshot["selected_params"]["use_citations"] is True


def test_interact_upstream_edit_preserves_nullable_downstream_value() -> None:
    def config(hp: HP) -> Dict[str, Any]:
        top_k = hp.int(30, name="top_k", min=1, max=100)
        optional_note = hp.text("fallback", name="optional_note", allow_none=True)
        return {"top_k": top_k, "optional_note": optional_note}

    result = interact(config, values={"optional_note": None})

    snapshot = result.dispatch({"protocol_version": 1, "type": "set_value", "path": "top_k", "value": 25})

    assert snapshot["status"] == "applied"
    assert snapshot["selected_params"] == {"top_k": 25, "optional_note": None}


def _encoder(hp: HP) -> Dict[str, Any]:
    size = hp.select(["small", "base"], name="size", default="small")
    hidden_size = hp.int(384 if size == "small" else 768, name="hidden_size", min=1)
    num_heads = hp.int(6 if size == "small" else 12, name="num_heads", min=1)
    return {"size": size, "hidden_size": hidden_size, "num_heads": num_heads}


_ATTENTION_PRESETS = {
    "small": {"hidden_size": 384, "num_heads": 6},
    "base": {"hidden_size": 768, "num_heads": 12},
}


def _attention(hp: HP, preset: Dict[str, int]) -> Dict[str, int]:
    return {
        "hidden_size": hp.int(preset["hidden_size"], name="hidden_size", min=1),
        "num_heads": hp.int(preset["num_heads"], name="num_heads", min=1),
    }


def _preset_encoder(hp: HP) -> Dict[str, Any]:
    preset = hp.select(["small", "base"], name="preset", default="small")
    return {"preset": preset, "attention": hp.nest(_attention, name="attention", preset=_ATTENTION_PRESETS[preset])}


def _nested_model(hp: HP) -> Dict[str, Any]:
    return {"encoder": hp.nest(_preset_encoder, name="encoder")}


def test_interact_upstream_edit_rederives_dependent_default() -> None:
    """A default computed from an upstream choice follows that choice.

    Regression (0.9.1): an upstream edit carried every current draft value
    forward, defaults included, so ``hidden_size`` stayed 384 after
    ``size="base"`` while ``instantiate`` gave 768."""

    result = interact(_encoder)

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "size", "value": "base"})

    assert result.params == {"size": "base", "hidden_size": 768, "num_heads": 12}
    assert result.params == instantiate_with_params(_encoder, values={"size": "base"}).params

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "size", "value": "small"})

    assert result.params == {"size": "small", "hidden_size": 384, "num_heads": 6}


def test_interact_upstream_edit_keeps_user_value_and_rederives_untouched_defaults() -> None:
    """A value the user set survives an upstream edit (the 0.9.0 regression);
    a sibling the user never touched still re-derives its default (the 0.9.1
    regression). The session then matches ``instantiate`` with the user's values."""

    result = interact(_encoder)

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "hidden_size", "value": 1000})
    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "size", "value": "base"})

    assert result.params == {"size": "base", "hidden_size": 1000, "num_heads": 12}
    assert result.params == instantiate_with_params(_encoder, values={"hidden_size": 1000, "size": "base"}).params


def test_interact_nested_upstream_edit_rederives_dependent_defaults() -> None:
    result = interact(_nested_model)

    assert result.params == {
        "encoder.preset": "small",
        "encoder.attention.hidden_size": 384,
        "encoder.attention.num_heads": 6,
    }

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "encoder.preset", "value": "base"})

    assert result.params == {
        "encoder.preset": "base",
        "encoder.attention.hidden_size": 768,
        "encoder.attention.num_heads": 12,
    }
    assert result.params == instantiate_with_params(_nested_model, values={"encoder.preset": "base"}).params


def test_interact_nested_upstream_edit_keeps_user_value_and_rederives_untouched_defaults() -> None:
    result = interact(_nested_model)

    result.dispatch(
        {"protocol_version": 1, "type": "set_value", "path": "encoder.attention.hidden_size", "value": 1000}
    )
    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "encoder.preset", "value": "base"})

    assert result.params == {
        "encoder.preset": "base",
        "encoder.attention.hidden_size": 1000,
        "encoder.attention.num_heads": 12,
    }
    assert (
        result.params
        == instantiate_with_params(
            _nested_model,
            values={"encoder.attention.hidden_size": 1000, "encoder.preset": "base"},
        ).params
    )


def test_interact_forced_value_is_not_carried_as_a_user_choice() -> None:
    """When an option list narrows, the session falls back to what is left.
    That forced value is not the user's choice, so it must not outlive the
    narrowing; the user's own choice comes back instead."""

    def config(hp: HP) -> Dict[str, str]:
        fill = hp.select(["none", "solid", "tint"], name="fill", default="solid")
        inks = ["tone"] if fill == "none" else ["cut", "tone", "ring"]
        ink = hp.select(inks, name="ink", default=inks[0])
        return {"fill": fill, "ink": ink}

    result = interact(config)

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "fill", "value": "none"})
    assert result.params == {"fill": "none", "ink": "tone"}

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "fill", "value": "tint"})
    assert result.params == {"fill": "tint", "ink": "cut"}

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "ink", "value": "ring"})
    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "fill", "value": "none"})
    assert result.params == {"fill": "none", "ink": "tone"}

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "fill", "value": "solid"})
    assert result.params == {"fill": "solid", "ink": "ring"}


def test_interact_reset_forgets_user_values_but_keeps_seeded_values() -> None:
    result = interact(_encoder, values={"num_heads": 8})

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "hidden_size", "value": 1000})
    result.dispatch({"protocol_version": 1, "type": "reset"})

    assert result.params == {"size": "small", "hidden_size": 384, "num_heads": 8}

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "size", "value": "base"})

    assert result.params == {"size": "base", "hidden_size": 768, "num_heads": 8}


def test_interact_branch_memory_rejects_incompatible_multi_value_history() -> None:
    def config(hp: HP) -> Dict[str, Any]:
        mode = hp.select(["a", "b"], name="mode", default="a")
        if mode == "a":
            values = hp.multi_int([1], name="values", min=0, max=5)
            return {"mode": mode, "values": values}
        return {"mode": mode, "enabled": hp.bool(True, name="enabled")}

    result = interact(config)

    snapshot = result.dispatch({"protocol_version": 1, "type": "set_value", "path": "values", "value": [99]})

    assert snapshot["status"] == "error"

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "mode", "value": "b"})
    snapshot = result.dispatch({"protocol_version": 1, "type": "set_value", "path": "mode", "value": "a"})

    assert snapshot["status"] == "applied"
    assert result.value == {"mode": "a", "values": [1]}
    assert result.params == {"mode": "a", "values": [1]}


def test_interact_widget_view_dispatches_actions_to_same_session() -> None:
    def config(hp: HP) -> Dict[str, int]:
        return {"count": hp.int(1, name="count", min=1, max=5)}

    result = interact(config)
    widget = result.interact()

    widget.action = {"protocol_version": 1, "id": "test-action", "type": "set_value", "path": "count", "value": 2}

    assert widget.snapshot["selected_params"] == {"count": 2}
    assert result.value == {"count": 2}


def test_interact_widget_decodes_numeric_transport_values() -> None:
    def child(hp: HP) -> Dict[str, float]:
        return {"temperature": hp.float(0.5, name="temperature", min=0.0, max=2.0)}

    def config(hp: HP) -> Dict[str, Any]:
        return {"child": hp.nest(child, name="child")}

    result = interact(config)
    widget = result.interact()

    widget.action = {
        "protocol_version": 1,
        "id": "test-action",
        "type": "set_value",
        "path": "child.temperature",
        "encoded_value": {"kind": "float", "value": "1"},
    }

    assert result.params == {"child.temperature": 1.0}
    assert isinstance(result.params["child.temperature"], float)


def test_interact_widget_decodes_empty_multi_value_transport_as_empty_list() -> None:
    def config(hp: HP) -> Dict[str, list[int]]:
        return {"values": hp.multi_int([1, 2], name="values", min=0, max=5)}

    result = interact(config)
    widget = result.interact()

    widget.action = {
        "protocol_version": 1,
        "id": "test-action",
        "type": "set_value",
        "path": "values",
        "encoded_value": {"kind": "multi_int", "value": ""},
    }

    assert result.params == {"values": []}


def test_interact_snapshot_exposes_rules_metadata_for_notebook_renderer() -> None:
    then_specs = [
        field.text(name="prompt", multiline=True),
        field.bool(name="use_citations"),
    ]
    default_rules = [
        Rule(
            when=And(Leaf("audience", "=", "internal")),
            then={"prompt": "Prefer protocol language.", "use_citations": True},
            name="internal",
        )
    ]

    def config(hp: HP) -> Dict[str, list[Rule[Dict[str, Any]]]]:
        rules = hp.rules(
            when=[
                field.select(["internal", "operations"], name="audience"),
                field.multi_select(["user_manual", "catalog"], name="document_tag"),
            ],
            then=then_specs,
            name="prompt_rules",
            default=default_rules,
        )
        return {"rules": rules}

    result = interact(config)
    snapshot = result.snapshot
    parameter = snapshot["schema"]["parameters"][0]

    assert parameter["kind"] == "rules"
    assert parameter["metadata"]["field_specs"][0]["name"] == "audience"
    assert parameter["metadata"]["field_specs"][0]["operators"] == ["=", "!=", "in", "not_in"]
    assert parameter["metadata"]["then_specs"] == [
        {"type": "text", "name": "prompt", "multiline": True, "operators": ["=", "contains"]},
        {"type": "bool", "name": "use_citations", "operators": ["is"]},
    ]
    assert snapshot["selected_params"]["prompt_rules"] == [
        {
            "when": {
                "combinator": "and",
                "conditions": [{"field": "audience", "operator": "=", "value": "internal"}],
            },
            "then": {"prompt": "Prefer protocol language.", "use_citations": True},
            "name": "internal",
        }
    ]


def test_interact_widget_round_trips_rules_action_values() -> None:
    def config(hp: HP) -> Dict[str, list[Rule[str]]]:
        rules = hp.rules(
            when=[field.select(["internal", "operations"], name="audience")],
            then=field.text(name="prompt", multiline=True),
            name="prompt_rules",
        )
        return {"rules": rules}

    result = interact(config)
    widget = result.interact()
    new_rules = [
        {
            "when": {
                "combinator": "and",
                "conditions": [{"field": "audience", "operator": "=", "value": "operations"}],
            },
            "then": "Use runbook language.",
        }
    ]

    widget.action = {
        "protocol_version": 1,
        "id": "rules-action",
        "type": "set_value",
        "path": "prompt_rules",
        "value": new_rules,
    }

    assert isinstance(result.value["rules"][0], Rule)
    assert result.value["rules"][0].then == "Use runbook language."
    assert result.params == {"prompt_rules": new_rules}


def test_interact_multiple_widget_views_share_session_updates() -> None:
    def config(hp: HP) -> Dict[str, int]:
        return {"count": hp.int(1, name="count", min=1, max=5)}

    result = interact(config)
    first = result.interact()
    second = result.interact()

    first.action = {"protocol_version": 1, "id": "test-action", "type": "set_value", "path": "count", "value": 4}

    assert first.snapshot["selected_params"] == {"count": 4}
    assert second.snapshot["selected_params"] == {"count": 4}
    assert result.value == {"count": 4}


def test_interact_css_background_shim_is_hypster_scoped() -> None:
    """ADR-0002: anywidget CSS loads globally, so the host-background shim must
    only affect output cells that actually contain a Hypster widget."""
    from pathlib import Path

    import hypster.interactive.widget as widget_module

    css = (Path(widget_module.__file__).parent / "interact.css").read_text()

    assert ".cell-output-ipywidget-background:has(.hypster-widget)" in css
    assert ".vscode-cell-output:has(.hypster-widget)" in css
    # No unscoped host-container rule may remain.
    for line in css.splitlines():
        selector = line.strip().rstrip(",{").strip()
        if selector.startswith((".jp-", ".cell-output", ".output", ".vscode-", ".widget-subarea")):
            assert ":has(.hypster-widget)" in selector, f"unscoped host selector: {selector}"


def test_set_value_unreachable_path_surfaces_backend_error() -> None:
    """CONTEXT.md: the controller must not duplicate backend validation —
    unreachable paths get the backend's unknown-parameter error."""

    def config(hp: HP) -> Dict[str, int]:
        return {"count": hp.int(1, name="count", min=1, max=5)}

    result = interact(config)

    with pytest.raises(ValueError, match="Unknown or unreachable parameters"):
        result.dispatch({"protocol_version": 1, "type": "set_value", "path": "nope", "value": 3})


def _strategy(hp: HP) -> Dict[str, Any]:
    strategy = hp.select(["direct", "agent"], name="strategy", default="direct")
    if strategy == "agent":
        return {"strategy": strategy, "instructions": hp.text("default brief", name="instructions")}
    return {"strategy": strategy}


def test_interact_seed_for_a_branch_not_yet_reachable_takes_effect_when_it_opens() -> None:
    seed = {"strategy": "direct", "instructions": "seeded brief"}
    result = interact(_strategy, values=seed, on_unknown="ignore")
    assert result.params == {"strategy": "direct"}

    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "strategy", "value": "agent"})

    expected = instantiate_with_params(_strategy, values={**seed, "strategy": "agent"}).params
    assert result.params == expected == {"strategy": "agent", "instructions": "seeded brief"}

    result.dispatch({"protocol_version": 1, "type": "reset"})
    result.dispatch({"protocol_version": 1, "type": "set_value", "path": "strategy", "value": "agent"})
    assert result.params["instructions"] == "seeded brief"


def _sometimes_pinned(hp: HP) -> Dict[str, Any]:
    def child(hp: HP) -> int:
        return hp.int(1, name="x")

    mode = hp.select(["open", "pinned"], name="mode", default="open")
    x = hp.nest(child, name="child", values={"x": 3} if mode == "pinned" else None)
    return {"mode": mode, "x": x, "later": hp.int(0, name="later")}


def _set(path: str, value: Any) -> Dict[str, Any]:
    return {"protocol_version": 1, "type": "set_value", "path": path, "value": value}


def test_interact_user_value_waits_while_a_branch_pins_that_parameter() -> None:
    result = interact(_sometimes_pinned)
    result.dispatch(_set("child.x", 5))

    snapshot = result.dispatch(_set("mode", "pinned"))

    assert snapshot["status"] == "applied"
    assert snapshot["draft_values"] == result.params == {"mode": "pinned", "child.x": 3, "later": 0}

    result.dispatch(_set("later", 1))
    assert result.params == {"mode": "pinned", "child.x": 3, "later": 1}

    result.dispatch(_set("mode", "open"))
    assert result.params["child.x"] == 5


def test_interact_reports_an_edit_that_contradicts_a_pin_until_it_is_undone() -> None:
    result = interact(_sometimes_pinned, values={"mode": "pinned"})

    snapshot = result.dispatch(_set("child.x", 5))

    assert snapshot["status"] == "error"
    assert snapshot["error"]["message"].startswith("Parameter 'child.x': conflicts with hp.nest(values=...)")
    assert result.dispatch(_set("later", 1))["status"] == "error"

    result.dispatch(_set("mode", "open"))
    assert result.params["child.x"] == 5
    result.dispatch(_set("mode", "pinned"))
    assert result.params["child.x"] == 3


def test_interact_refuses_a_seed_that_contradicts_a_pin() -> None:
    with pytest.raises(HPCallError, match=r"^Parameter 'child\.x': conflicts"):
        interact(_sometimes_pinned, values={"mode": "pinned", "child.x": 5})


def test_interact_rederives_a_pin_in_a_reopened_group() -> None:
    def first(hp: HP) -> int:
        return hp.int(1, name="x")

    def second(hp: HP) -> int:
        return hp.int(1, name="z")

    def config(hp: HP) -> Dict[str, Any]:
        x = hp.nest(first, name="group")
        size = hp.select(["small", "base"], name="size", default="small")
        z = hp.nest(second, name="group", values={"z": 10 if size == "small" else 20})
        return {"x": x, "size": size, "z": z}

    result = interact(config)
    result.dispatch(_set("size", "base"))

    assert result.value == {"x": 1, "size": "base", "z": 20}
    assert result.params == {"group.x": 1, "size": "base", "group.z": 20}


def test_interact_state_shares_no_list_with_its_caller() -> None:
    def config(hp: HP) -> Dict[str, Any]:
        return {"size": hp.int(1, name="size"), "tags": hp.multi_text(["a"], name="tags")}

    seed = ["seeded"]
    result = interact(config, values={"tags": seed})
    seed.append("later")
    result.params["tags"].append("later")
    result.snapshot["draft_values"]["tags"].append("later")
    result.snapshot["selected_params"]["tags"].append("later")

    assert result.params["tags"] == result.snapshot["draft_values"]["tags"] == ["seeded"]
    result.dispatch({"protocol_version": 1, "type": "reset"})
    assert result.params["tags"] == ["seeded"]

    edited = ["edited"]
    result.dispatch(_set("tags", edited))
    edited.append("later")
    result.dispatch(_set("size", 2))
    assert result.params == {"size": 2, "tags": ["edited"]}


_USER_VALUES = [
    pytest.param(lambda hp: hp.select(["a", "b"], name="p"), "custom", "custom", id="select-custom"),
    pytest.param(lambda hp: hp.select({"a": 1, "b": 2}, name="p"), "custom", "custom", id="select-dict-custom"),
    pytest.param(
        lambda hp: hp.multi_select(["a", "b"], name="p"), ["b", "custom"], ["b", "custom"], id="multi_select-custom"
    ),
    pytest.param(lambda hp: hp.float(0.5, name="p"), 1, 1.0, id="float-from-int"),
    pytest.param(lambda hp: hp.multi_float([0.5], name="p"), [1, 2.5], [1.0, 2.5], id="multi_float-from-int"),
    pytest.param(lambda hp: hp.int(5, name="p"), 7.0, 7, id="int-from-float"),
    pytest.param(lambda hp: hp.multi_int([5], name="p"), [7.0], [7], id="multi_int-from-float"),
]


@pytest.mark.parametrize("seeded", [True, False], ids=["seeded", "set"])
@pytest.mark.parametrize("declare, value, recorded", _USER_VALUES)
def test_interact_upstream_edit_keeps_every_user_value_hp_accepts(
    declare: Any, value: Any, recorded: Any, seeded: bool
) -> None:
    def config(hp: HP) -> Dict[str, Any]:
        return {"size": hp.int(1, name="size"), "p": declare(hp)}

    result = interact(config, values={"p": value} if seeded else None)
    if not seeded:
        result.dispatch(_set("p", value))
    assert result.params == {"size": 1, "p": recorded}

    snapshot = result.dispatch(_set("size", 2))

    assert snapshot["draft_values"]["p"] == value
    assert result.params == instantiate_with_params(config, values={"size": 2, "p": value}).params
    assert result.params == {"size": 2, "p": recorded}

    result.dispatch(_set("size", 1))
    assert result.params == {"size": 1, "p": recorded}


def test_interact_custom_choice_yields_where_options_are_closed_and_returns_after() -> None:
    def config(hp: HP) -> Dict[str, Any]:
        closed = hp.bool(False, name="closed")
        return {"closed": closed, "model": hp.select(["a", "b"], name="model", options_only=closed)}

    result = interact(config, values={"model": "custom"})

    snapshot = result.dispatch(_set("closed", True))
    assert snapshot["status"] == "applied"
    assert result.params == {"closed": True, "model": "a"}

    result.dispatch(_set("closed", False))
    assert result.params == {"closed": False, "model": "custom"}


def test_interact_custom_choice_waits_while_a_branch_pins_that_parameter() -> None:
    def child(hp: HP) -> str:
        return hp.select(["a", "b"], name="model")

    def config(hp: HP) -> Dict[str, Any]:
        mode = hp.select(["open", "pinned"], name="mode")
        model = hp.nest(child, name="child", values={"model": "b"} if mode == "pinned" else None)
        return {"mode": mode, "model": model, "later": hp.int(0, name="later")}

    result = interact(config)
    result.dispatch(_set("child.model", "custom"))

    snapshot = result.dispatch(_set("mode", "pinned"))
    assert snapshot["status"] == "applied"
    assert snapshot["draft_values"] == result.params == {"mode": "pinned", "child.model": "b", "later": 0}

    result.dispatch(_set("later", 1))
    result.dispatch(_set("mode", "open"))
    assert result.params == {"mode": "open", "child.model": "custom", "later": 1}


def test_interact_multi_select_drops_a_listed_choice_the_new_options_lack() -> None:
    def config(hp: HP) -> Dict[str, Any]:
        full = hp.bool(True, name="full")
        tools = hp.multi_select(["read", "write"] if full else ["read"], name="tools", default=["read"])
        return {"full": full, "tools": tools}

    result = interact(config)
    result.dispatch(_set("tools", ["read", "write"]))

    result.dispatch(_set("full", False))
    assert result.params == {"full": False, "tools": ["read"]}

    result.dispatch(_set("full", True))
    assert result.params == {"full": True, "tools": ["read", "write"]}


def test_interact_seeded_listed_choice_falls_back_when_its_branch_opens_and_then_narrows() -> None:
    def config(hp: HP) -> Dict[str, Any]:
        mode = hp.select(["off", "wide", "narrow"], name="mode")
        if mode == "off":
            return {"mode": mode}
        return {"mode": mode, "model": hp.select(["a", "b"] if mode == "wide" else ["a"], name="model")}

    result = interact(config, values={"model": "b"}, on_unknown="ignore")

    result.dispatch(_set("mode", "wide"))
    assert result.params == {"mode": "wide", "model": "b"}
    result.dispatch(_set("mode", "narrow"))
    assert result.params == {"mode": "narrow", "model": "a"}


def test_interact_reports_a_config_error_instead_of_replacing_the_user_value() -> None:
    def config(hp: HP) -> Dict[str, Any]:
        size = hp.int(1, name="size")
        rate = hp.float(0.5, name="rate")
        if size * rate > 10:
            raise ValueError("size times rate is too large")
        return {"size": size, "rate": rate}

    result = interact(config)
    result.dispatch(_set("rate", 4.0))

    snapshot = result.dispatch(_set("size", 5))

    assert snapshot["status"] == "error"
    assert snapshot["error"]["message"] == "size times rate is too large"
    result.dispatch(_set("size", 2))
    assert result.params == {"size": 2, "rate": 4.0}
