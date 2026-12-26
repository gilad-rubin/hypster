import re
from collections.abc import Callable
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
DOCS = ROOT / "docs"
SUMMARY = DOCS / "SUMMARY.md"
RELEASE_GUIDE = DOCS / "contributing" / "releasing.md"
RELEASE_WORKFLOW = ROOT / ".github" / "workflows" / "release.yml"
UPGRADE_TO_0_10 = DOCS / "migration" / "upgrade-0.9-to-0.10.md"
MIGRATION_PAGES = (
    DOCS / "migration" / "upgrade-0.7-to-0.8.md",
    DOCS / "migration" / "upgrade-0.8-to-0.9.md",
    UPGRADE_TO_0_10,
)
NEW_VISIBLE_PAGES = (
    *MIGRATION_PAGES,
    DOCS / "reference" / "currently-tested-environments.md",
    DOCS / "contributing" / "releasing.md",
)
MARKED_PYTHON = re.compile(r"<!-- test: exec -->\s*```python\n(.*?)\n```", re.DOTALL)
PYTHON_BLOCK = re.compile(r"```python\n(.*?)\n```", re.DOTALL)
MARKDOWN_LINK = re.compile(r"(?<!!)\[[^\]]+\]\(([^)]+)\)")


def test_issue_89_pages_are_in_gitbook_summary() -> None:
    summary = SUMMARY.read_text()

    for page in NEW_VISIBLE_PAGES:
        relative = page.relative_to(DOCS).as_posix()
        assert f"]({relative})" in summary, f"{relative} is missing from docs/SUMMARY.md"


@pytest.mark.parametrize("page", NEW_VISIBLE_PAGES, ids=lambda path: path.name)
def test_issue_89_pages_have_no_broken_local_links(page: Path) -> None:
    for target in MARKDOWN_LINK.findall(page.read_text()):
        if "://" in target or target.startswith(("#", "mailto:")):
            continue
        path_text = target.split("#", 1)[0]
        if not path_text:
            continue
        resolved = (page.parent / path_text).resolve()
        assert resolved.exists(), f"{page.relative_to(ROOT)} links to missing {target}"


@pytest.mark.parametrize("page", MIGRATION_PAGES, ids=lambda path: path.name)
def test_migration_pages_have_runnable_current_api_examples(page: Path) -> None:
    snippets = MARKED_PYTHON.findall(page.read_text())
    assert snippets, f"{page.relative_to(ROOT)} has no marked runnable Python examples"

    for index, snippet in enumerate(snippets, start=1):
        namespace = {"__name__": f"docs_example_{page.stem}_{index}"}
        exec(compile(snippet, f"{page}::snippet-{index}", "exec"), namespace)


def _first_readme_example() -> list[str]:
    return PYTHON_BLOCK.findall((ROOT / "README.md").read_text(encoding="utf-8"))[:1]


def _docs_home_walkthrough() -> list[str]:
    steps = (DOCS / "README.md").read_text(encoding="utf-8").split("{% endstepper %}")[0]
    return PYTHON_BLOCK.findall(steps)


def _upgrade_examples() -> list[str]:
    return MARKED_PYTHON.findall(UPGRADE_TO_0_10.read_text(encoding="utf-8"))


@pytest.mark.parametrize("load_snippets", (_first_readme_example, _docs_home_walkthrough, _upgrade_examples))
def test_examples_print_the_output_their_comments_show(
    load_snippets: Callable[[], list[str]], capsys: pytest.CaptureFixture[str]
) -> None:
    source = "\n".join(load_snippets())
    documented = [line[2:] for line in source.splitlines() if line.startswith("# ")]
    assert documented, "the examples show no output"

    exec(compile(source, load_snippets.__name__, "exec"), {"__name__": "docs_example"})

    assert capsys.readouterr().out.splitlines() == documented


def test_release_guide_tracks_exact_source_and_immutable_recovery_contract() -> None:
    guide = RELEASE_GUIDE.read_text()
    workflow = RELEASE_WORKFLOW.read_text()

    assert guide.count('-f expected_sha="$RELEASE_SHA"') == 2
    assert "expected_sha:" in workflow
    assert "Source drift:" in workflow
    assert 'gh release upload "$TAG" "$path"' in workflow
    assert "--clobber" not in workflow
