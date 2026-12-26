from pathlib import Path
from typing import Any, Iterator

import pytest
import yaml

WORKFLOWS = sorted((Path(__file__).parents[1] / ".github" / "workflows").glob("*.y*ml"))


def _strings(node: Any) -> Iterator[str]:
    if isinstance(node, dict):
        for value in node.values():
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)
    elif isinstance(node, str):
        yield node


def _moving_runners(workflow: dict[str, Any]) -> list[str]:
    return [
        f"{name}: {label}"
        for name, job in workflow["jobs"].items()
        for label in _strings([job.get("runs-on"), job.get("strategy")])
        if "-latest" in label
    ]


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_every_job_names_a_fixed_runner_image(path: Path) -> None:
    assert _moving_runners(yaml.safe_load(path.read_text())) == []


@pytest.mark.parametrize(
    "job, moving",
    [
        ({"runs-on": "ubuntu-latest"}, ["job: ubuntu-latest"]),
        ({"runs-on": ["self-hosted", "macos-latest-large"]}, ["job: macos-latest-large"]),
        ({"runs-on": {"group": "g", "labels": "windows-latest"}}, ["job: windows-latest"]),
        (
            {"runs-on": "${{ matrix.os }}", "strategy": {"matrix": {"include": [{"os": "macos-latest"}]}}},
            ["job: macos-latest"],
        ),
        ({"runs-on": "ubuntu-24.04"}, []),
    ],
)
def test_the_runner_check_sees_every_way_to_name_a_runner(job: dict[str, Any], moving: list[str]) -> None:
    assert _moving_runners({"jobs": {"job": job}}) == moving
