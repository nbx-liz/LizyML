"""H-0131 acceptance 10: the documents describe the sealed registries.

Until H-0131, BLUEPRINT §2.1, ARCHITECTURE.md, README.md and the PR template
said four concerns were reviewed by hand until H-0131's implementation was
merged, and documented ``MetricRegistry`` / ``CalibratorRegistry`` as a shared
store implementation modules register into. After it, concerns 1 and 2 are
reviewed with no deadline, 3 and 4 are held by tests within a stated boundary,
and the two names may appear only in the one sentence of BLUEPRINT §2.1 that
says H-0131 removed them (the H-0051 disposition still anchors them there).
Each check has a negative control that puts old text back and shows the check
fails.

The documents are read by sentence, not by Markdown structure (owner rulings,
#366 issuecomment-7258396281 and -7265117316): every whitespace run, newlines
and indentation included, is collapsed to one space, and the text is split at
``。`` and at ``. ``, so neither wrapping, indentation nor a line prefix (``#``,
``-``, a number) can split a sentence away from the check. 「`. ` は前の文字が
数字でないときだけ文の終わりとする（番号つきの list の印で文を分けないため）」:
a ``1. `` that lands mid-sentence after the newline is joined stays inside
the sentence. The removal exception is closed on purpose and applies only in
BLUEPRINT.md: a sentence there may name the old registries only when it
equals ``REMOVAL_SENTENCE`` exactly, and the same sentence in any other
document is refused. Rewording that sentence in BLUEPRINT.md means updating
``REMOVAL_SENTENCE`` in the same change; that failure is the intended
behaviour, not a defect of the check.

What the test promises (owner ruling, #366 issuecomment-7265552489): with
this rule (a digit is any Unicode digit), the shipped documents hold
no old registry name outside the exemption and no H-0131 deadline sentence.
A new spelling that slips past the rule (other characters, markup or symbols
inside ``H-0131``, an HTML comment) is outside the promise and left to
review.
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
#: ``。``, or ``. `` after a character that is not a digit (so ``1. `` does not
#: end a sentence).
_SENTENCE_END = re.compile(r"。|(?<!\d)\. ")
_WHITESPACE = re.compile(r"\s+")
#: The only document whose removal sentence is exempt (-7265117316).
_REMOVAL_DOCUMENT = "BLUEPRINT.md"


def _read(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


def _section(text: str, start: str, end: str) -> str:
    head = text.index(start)
    return text[head : text.index(end, head)]


#: The one sentence that may name the old registries: BLUEPRINT §2.1's removal
#: sentence, which keeps H-0051's anchors, as :func:`_sentences` yields it (its
#: list-item prefix included). Closed on purpose: rewording the sentence in
#: BLUEPRINT.md fails this test until this constant changes in the same change.
REMOVAL_SENTENCE = (
    "- 旧 `MetricRegistry`・`CalibratorRegistry`（と `_Registry`）は H-0131 で消した"
)


def _sentences(text: str) -> list[str]:
    """*text* with every whitespace run made one space, split at ``。`` and ``. ``."""
    joined = _WHITESPACE.sub(" ", text)
    return [part.strip() for part in _SENTENCE_END.split(joined) if part.strip()]


def _is_deadline(sentence: str) -> bool:
    """H-0131 together with まで / merged, or "until H-0131"."""
    lowered = sentence.lower()
    return ("H-0131" in sentence and ("まで" in sentence or "merged" in lowered)) or (
        "until h-0131" in lowered
    )


def _stale_lines(name: str, text: str) -> list[str]:
    """Sentences of *text* that still describe the registries as they were."""
    stale: list[str] = []
    for sentence in _sentences(text):
        exempt = name == _REMOVAL_DOCUMENT and sentence == REMOVAL_SENTENCE
        if _OLD_NAME.search(sentence) and not exempt:
            stale.append(f"{name}: old registry name: {sentence[:160]}")
        if _is_deadline(sentence):
            stale.append(f"{name}: deadline sentence: {sentence[:160]}")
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


@pytest.mark.parametrize("name", DOCUMENTS)
def test_control_a_deadline_wrapped_over_two_lines_is_caught(name: str) -> None:
    wrapped = (
        "この規則は H-0131 の実装と、それに対応する architecture のテストが\n"
        "merge されるまで、レビューだけで守る。\n"
    )
    assert not any(_is_deadline(line) for line in wrapped.splitlines())
    with pytest.raises(AssertionError):
        _assert_current(name, _read(name) + "\n\n" + wrapped)


#: Deadline sentences wrapped so that a continuation line starts with a prefix
#: Markdown would read as a new block. The first is the round-2 reviewer's case.
PREFIXED_DEADLINES = {
    "issue_reference": (
        "この規則は H-0131 の実装（\n"
        "#366）と、それに対応する architecture のテストが merge されるまで、"
        "レビューだけで守る。\n"
    ),
    "list_item": (
        "この規則は H-0131 の実装と、\n"
        "- それに対応する architecture のテストが merge されるまで、"
        "レビューだけで守る。\n"
    ),
    "heading": (
        "この規則は H-0131 の実装と、\n"
        "## それに対応する architecture のテストが merge されるまで、"
        "レビューだけで守る。\n"
    ),
    "numbered_item": "この規則は H-0131 の\n1. 実装が merge されるまで守る。\n",
    # -7265552489: a full-width numbered marker is a digit too.
    "fullwidth_numbered_item": (
        "この規則は H-0131 の\n１. 実装が merge されるまで守る。\n"
    ),
}


@pytest.mark.parametrize("case", sorted(PREFIXED_DEADLINES))
@pytest.mark.parametrize("name", DOCUMENTS)
def test_control_a_deadline_split_by_a_line_prefix_is_caught(
    name: str, case: str
) -> None:
    text = PREFIXED_DEADLINES[case]
    assert not any(_is_deadline(line) for line in text.splitlines()), case
    with pytest.raises(AssertionError):
        _assert_current(name, _read(name) + "\n\n" + text)


#: Deadline sentences wrapped onto an indented line, one per branch of
#: :func:`_is_deadline` that reads English (-7265117316).
INDENTED_DEADLINES = {
    "until_branch": "Concerns 3 and 4 are reviewed by hand until\n    H-0131 lands.\n",
    "merged_branch": (
        "Concerns 3 and 4 are reviewed by hand until the H-0131\n"
        "    implementation is merged.\n"
    ),
}


@pytest.mark.parametrize("case", sorted(INDENTED_DEADLINES))
@pytest.mark.parametrize("name", DOCUMENTS)
def test_control_a_deadline_wrapped_onto_an_indented_line_is_caught(
    name: str, case: str
) -> None:
    text = INDENTED_DEADLINES[case]
    assert not any(_is_deadline(line) for line in text.splitlines()), case
    with pytest.raises(AssertionError):
        _assert_current(name, _read(name) + "\n\n" + text)


@pytest.mark.parametrize("name", [d for d in DOCUMENTS if d != _REMOVAL_DOCUMENT])
def test_control_the_removal_sentence_outside_blueprint_is_caught(name: str) -> None:
    # The `。` ends the document's last text, so the copy is a sentence of its
    # own and only the BLUEPRINT-only rule can refuse it.
    text = _read(name) + "。\n\n" + REMOVAL_SENTENCE + "。\n"
    assert REMOVAL_SENTENCE in _sentences(text)
    with pytest.raises(AssertionError):
        _assert_current(name, text)


@pytest.mark.parametrize("name", DOCUMENTS)
def test_control_an_old_name_beside_other_removal_words_is_caught(name: str) -> None:
    loose = (
        "H-0131 removed the review deadline. Use MetricRegistry.register to add "
        "a metric."
    )
    with pytest.raises(AssertionError):
        _assert_current(name, _read(name) + "\n\n" + loose + "\n")


def _assert_removal_sentence(blueprint: str) -> None:
    """§2.1 names the old registries in exactly one sentence, the removal sentence.

    Read from the normalised sentences, not physical lines, so wrapping the
    unchanged sentence passes (-7265117316).
    """
    section = _section(blueprint, "## 2.1 ", "## 2.2 ")
    named = [s for s in _sentences(section) if _OLD_NAME.search(s)]
    assert named == [REMOVAL_SENTENCE], named
    assert "MetricRegistry" in named[0] and "CalibratorRegistry" in named[0]
    assert "H-0131 で消した" in named[0]
    assert _sentences(blueprint).count(REMOVAL_SENTENCE) == 1


def test_the_removal_line_keeps_both_old_names_in_blueprint() -> None:
    """The H-0051 disposition anchors both names; only the removal line holds them."""
    _assert_removal_sentence(_read("BLUEPRINT.md"))


_SHIPPED_TAIL = "（と `_Registry`）は H-0131 で消した。"
_WRAPPED_TAIL = "（と `_Registry`）は\n      H-0131 で消した。"


def test_the_removal_sentence_wrapped_but_unchanged_still_passes() -> None:
    """A positive case: wrapping before ``H-0131`` keeps the same sentence."""
    blueprint = _read("BLUEPRINT.md")
    assert blueprint.count(_SHIPPED_TAIL) == 1
    wrapped = blueprint.replace(_SHIPPED_TAIL, _WRAPPED_TAIL)
    _assert_removal_sentence(wrapped)
    _assert_current("BLUEPRINT.md", wrapped)


def test_control_the_wrapped_removal_sentence_changed_is_caught() -> None:
    blueprint = _read("BLUEPRINT.md")
    assert blueprint.count(_SHIPPED_TAIL) == 1
    changed = blueprint.replace(
        _SHIPPED_TAIL, _WRAPPED_TAIL.replace("消した", "消す予定である")
    )
    with pytest.raises(AssertionError):
        _assert_removal_sentence(changed)
    with pytest.raises(AssertionError):
        _assert_current("BLUEPRINT.md", changed)


def test_blueprint_states_how_each_concern_is_held() -> None:
    section = _section(_read("BLUEPRINT.md"), "## 2.1 ", "## 2.2 ")
    held = next(line for line in section.splitlines() if "4 つの懸念" in line)
    assert "期限なしでレビュー" in held
    assert "test_h0131_registry_seal.py" in held
    assert "`check_schema`" in section and "`_SCHEMA`" in section
    assert "テストが守る範囲" in section and "範囲の外" in section
    for name in ("metric_names", "calibrator_names", "validate_calibrator_params"):
        assert f"`{name}`" in section, name


def test_architecture_says_the_validator_builds_nothing() -> None:
    """``validate_calibrator_params`` is not one of the helpers returning an IF."""
    row = next(
        line
        for line in _read("ARCHITECTURE.md").splitlines()
        if line.startswith("| **Facade 独占** |")
    )
    builders = row[row.index("registry の helper（") : row.index("IF として返すこと")]
    assert "validate_calibrator_params" not in builders, builders
    assert (
        "`validate_calibrator_params` は、instance を作らずにクラスの "
        "`validate_params` を呼び、何も返さない" in row
    )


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
