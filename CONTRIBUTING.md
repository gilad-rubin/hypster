# Contributing

## Setup

```bash
uv sync --all-extras --dev
uv run pre-commit install
```

`pre-commit` is installed on Python 3.11 or newer; `uv sync` leaves it out on 3.10.

## Checks

```bash
uv run ruff format .
uv run ruff check .
uv run mypy src/hypster
uv run pytest
```

- Add a note to `CHANGELOG.md` for user-facing changes.
- Prefer small, focused PRs with tests.
