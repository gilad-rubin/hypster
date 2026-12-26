# Upgrade From 0.9 To 0.10

Hypster 0.10 raises an error when a caller passes a value that contradicts one fixed by `hp.nest(..., values=...)`. Version 0.9 dropped the caller's value and kept the parent's, without a warning. If your configs never pass `values=` to `hp.nest()`, this change does not affect them.

Two smaller changes can also affect existing code: [returned lists no longer share state with recorded params](#stop-relying-on-shared-lists), and [`is_in()` and `not_in()` refuse a bare string](#pass-lists-to-membership-conditions).

Install the target release and check the version:

```bash
uv add "hypster==0.10.*"
uv run python -c "import hypster; print(hypster.__version__)"
```

## Resolve Conflicts With `hp.nest(values=...)`

`values=` inside `hp.nest()` pins child parameters: the parent sets them and callers cannot change them. Here the parent pins `learning_rate` and the caller asks for something else.

Before, in 0.9:

```python
from hypster import HP, instantiate


def optimizer(hp: HP) -> dict:
    return {"learning_rate": hp.float(0.001, name="learning_rate")}


def training(hp: HP) -> dict:
    return hp.nest(optimizer, name="optimizer", values={"learning_rate": 0.005})


print(instantiate(training, values={"optimizer.learning_rate": 0.02}))
# {'learning_rate': 0.005}
```

The run used `0.005` and ignored the caller's `0.02`. The same call in 0.10 raises `HPCallError`:

<!-- test: exec -->
```python
from hypster import HP, HPCallError, instantiate


def optimizer(hp: HP) -> dict:
    return {"learning_rate": hp.float(0.001, name="learning_rate")}


def training(hp: HP) -> dict:
    return hp.nest(optimizer, name="optimizer", values={"learning_rate": 0.005})


try:
    instantiate(training, values={"optimizer.learning_rate": 0.02})
except HPCallError as error:
    print(error)
# Parameter 'optimizer.learning_rate': conflicts with hp.nest(values=...). Remove the caller value or move the default into the child.
```

Choose the fix by who should own the value.

### Keep The Pin

If the parent should decide, remove the value from the caller. The result is the one 0.9 gave you:

<!-- test: exec -->
```python
from hypster import HP, instantiate


def optimizer(hp: HP) -> dict:
    return {"learning_rate": hp.float(0.001, name="learning_rate")}


def training(hp: HP) -> dict:
    return hp.nest(optimizer, name="optimizer", values={"learning_rate": 0.005})


print(instantiate(training))
# {'learning_rate': 0.005}
```

### Let Callers Override The Value

If callers should decide, remove `values=` from `hp.nest()` and make the value the child's default:

<!-- test: exec -->
```python
from hypster import HP, instantiate


def optimizer(hp: HP) -> dict:
    return {"learning_rate": hp.float(0.005, name="learning_rate")}


def training(hp: HP) -> dict:
    return hp.nest(optimizer, name="optimizer")


print(instantiate(training))
# {'learning_rate': 0.005}
print(instantiate(training, values={"optimizer.learning_rate": 0.02}))
# {'learning_rate': 0.02}
```

This changes the result for any caller whose value 0.9 ignored: that value now takes effect.

### What Counts As A Conflict

* Repeating the pinned value is accepted, so params recorded by `instantiate_with_params()` in 0.9 still replay.
* Values are compared as the parameter records them. For an `hp.float` parameter, `1` matches `1.0`.
* `on_unknown="warn"` and `on_unknown="ignore"` do not turn the error off. They cover unknown and unreachable names only.
* The check also applies between an outer and an inner `hp.nest()` that pin the same parameter to different values.

`HPCallError` is a `ValueError`, so an existing `except ValueError` catches the conflict. The exact class is `NestedValueConflictError`, a subclass that is not exported from `hypster`; catch `HPCallError` instead.

See [Nested Configurations](../in-depth/nest.md#child-local-values) for the full behavior of `values=`.

## Stop Relying On Shared Lists

Changing a value returned by `hp.multi_*`, `hp.rules` or `hp.schema` no longer changes the recorded params. In 0.9, the example below recorded `["search", "always_on"]`, so a replay added the item a second time.

<!-- test: exec -->
```python
from hypster import HP, instantiate_with_params


def agent(hp: HP) -> list:
    tools = hp.multi_select(["search", "read"], name="tools", default=["search"])
    tools.append("always_on")
    return tools


run = instantiate_with_params(agent)
print(run.value)
# ['search', 'always_on']
print(run.params)
# {'tools': ['search']}
```

If you need the added item in the recorded params, make it one of the parameter's options and select it through `default=` or `values=`.

## Pass Lists To Membership Conditions

Rule conditions built with `is_in()` or `not_in()` now raise `TypeError` for a bare string. In 0.9, `region.is_in("north")` split the string into its characters, so the condition never held the region name. Wrap a single value in a list:

<!-- test: exec -->
```python
from hypster import field

region = field.select(["north", "south"], name="region")

print(region.is_in(["north"]).value)
# ['north']
print(region.is_in({"ref": "user.region"}).value)
# {'ref': 'user.region'}
```

A reference such as `{"ref": "user.region"}` is now kept. Version 0.9 turned it into the list `["ref"]`. Any other mapping raises `TypeError`.

## Check Values In `interact()`

You do not need to change code that calls `interact()` unless its `values=` contradict a pin that is active at the start. That call now raises `HPCallError`.

During a session, a value the user set waits while a branch pins the same parameter to something else, and returns when the pin is gone. A default computed from an earlier choice follows that choice again.

## Verify The Upgrade

Find the nested calls, and look for the ones that pass `values=`:

```bash
rg -n -A 6 'hp\.nest\(' .
```

For each of those, check whether any caller, saved values file or test passes a different value for the same parameter. Then run your test suite: a conflict raises on the first run that reaches it.

For all 0.10 changes, including the new `SchemaField` options and exports, see the [changelog](../../CHANGELOG.md).
