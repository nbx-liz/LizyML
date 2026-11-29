"""H-0131 acceptance 10: the documents describe the sealed registries.

Until H-0131, BLUEPRINT §2.1, ARCHITECTURE.md, README.md and the PR template
said four concerns were reviewed by hand until H-0131's implementation was
merged, and documented ``MetricRegistry`` / ``CalibratorRegistry`` as a shared
store implementation modules register into. After it, concerns 1 and 2 are
reviewed with no deadline, 3 and 4 are held by tests within a stated boundary,
and the two names may appear only where a line says H-0131 removed them (the
H-0051 disposition still anchors them in BLUEPRINT). Each check has a negative
control that puts one old line back and shows the check fails.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
DOCUMENTS = (
    "BLUEPRINT.md",
    "ARCHITECTURE.md",
    "README.md",
    ".github/PULL_REQUEST_TEMPLATE.md",
)
_OLD_NAME = re.compile(
    r"(?<![A-Za-z0-9_])(MetricRegistry|CalibratorRegistry)(?![A-Za-z0-9_])"
)
_DEADLINE = re.compile(r"H-0131[^。.;]*(まで|merged)|until H-0131", re.IGNORECASE)


def _read(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


def _section(text: str, start: str, end: str) -> str:
    head = text.index(start)
    return text[head : text.index(end, head)]


def _stale_lines(name: str, text: str) -> list[str]:
    """Lines of *text* that still describe the registries as they were."""
    stale: list[str] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if _OLD_NAME.search(line) and not (
            "H-0131" in line and ("消した" in line or "removed" in line)
        ):
            stale.append(f"{name}:{number}: old registry name: {line.strip()[:120]}")
        if _DEADLINE.search(line):
            stale.append(f"{name}:{number}: deadline sentence: {line.strip()[:120]}")
    return stale


def _assert_current(name: str, text: str) -> None:
    stale = _stale_lines(name, text)
    assert not stale, "\n".join(stale)


@pytest.mark.parametrize("name", DOCUMENTS)
def test_no_document_keeps_the_old_registry_names_or_the_deadline(name: str) -> None:
    _assert_current(name, _read(name))


#: One old line per document, as it stood at b98a834.
OLD_LINES = {
    "BLUEPRINT.md": (
        "│   ├── registries.py               MetricRegistry, CalibratorRegistry"
    ),
    "ARCHITECTURE.md": "    class MetricRegistry:::ifClass {",
    "README.md": (
        "The following are checked by review until H-0131's implementation and "
        "the matching architecture tests are merged: (1) concrete assembly"
    ),
    ".github/PULL_REQUEST_TEMPLATE.md": (
        "- [ ] Layers 1-3 changed: none of the following outside the two exceptions "
        "in BLUEPRINT §2.1, checked by review until H-0131's implementation and the "
        "matching architecture tests are merged"
    ),
}


@pytest.mark.parametrize("name", DOCUMENTS)
def test_control_an_old_line_put_back_is_caught(name: str) -> None:
    with pytest.raises(AssertionError):
        _assert_current(name, _read(name) + "\n" + OLD_LINES[name] + "\n")


def test_control_the_blueprint_deadline_sentence_put_back_is_caught() -> None:
    old = (
        "  - この規則は規範だが、テストでは確かめない。R0〜R5 が確かめるのは、"
        "静的な import の辺だけである。H-0131 の実装と、それに対応する architecture "
        "のテストが merge されるまで、次の 4 つはレビューだけで守る"
    )
    with pytest.raises(AssertionError):
        _assert_current("BLUEPRINT.md", _read("BLUEPRINT.md") + "\n" + old + "\n")


def test_the_removal_line_keeps_both_old_names_in_blueprint() -> None:
    """The H-0051 disposition anchors both names; only the removal line holds them."""
    lines = [
        line
        for line in _section(_read("BLUEPRINT.md"), "## 2.1 ", "## 2.2 ").splitlines()
        if _OLD_NAME.search(line)
    ]
    assert len(lines) == 1, lines
    assert "MetricRegistry" in lines[0] and "CalibratorRegistry" in lines[0]
    assert "H-0131 で消した" in lines[0]


def test_blueprint_states_how_each_concern_is_held() -> None:
    section = _section(_read("BLUEPRINT.md"), "## 2.1 ", "## 2.2 ")
    held = next(line for line in section.splitlines() if "4 つの懸念" in line)
    assert "期限なしでレビュー" in held
    assert "test_h0131_registry_seal.py" in held
    assert "`check_schema`" in section and "`_SCHEMA`" in section
    assert "テストが守る範囲" in section and "範囲の外" in section
    for name in ("metric_names", "calibrator_names", "validate_calibrator_params"):
        assert f"`{name}`" in section, name


def test_the_pr_template_asks_only_about_concerns_one_and_two() -> None:
    item = next(
        line
        for line in _read(".github/PULL_REQUEST_TEMPLATE.md").splitlines()
        if "Layers 1-3 changed" in line
    )
    assert "(1) concrete assembly" in item and "(2) concrete type dispatch" in item
    assert "(3)" not in item and "(4)" not in item
    assert "new registry" in item and "Proposal" in item


def test_the_changelog_records_the_removal_and_the_preflight_code() -> None:
    unreleased = _section(_read("CHANGELOG.md"), "## [Unreleased]", "\n## [")
    removed = _section(unreleased, "### Removed", "\n### ")
    assert "MetricRegistry" in removed and "CalibratorRegistry" in removed
    changed = _section(unreleased, "### Changed", "\n### ")
    line = next(line for line in changed.splitlines() if "H-0131" in line)
    assert "CALIBRATION_NOT_SUPPORTED" in line and "KeyError" in line
