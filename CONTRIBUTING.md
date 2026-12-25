# Contributing to LizyML

Thank you for your interest in contributing to LizyML!

## Development Setup

```bash
git clone https://github.com/nbx-liz/LizyML.git
cd LizyML
uv sync --frozen --dev
git config core.hooksPath .githooks
```

## Workflow

1. **Branch from develop**: `feat/`, `fix/`, `docs/`
2. **Write tests first** (TDD): RED → GREEN → REFACTOR
3. **Run quality gates** before pushing: `make ci`
4. **Create PR** to `develop` (squash merge on GitHub)
5. **Conventional Commits**: `<type>(<scope>): <description>`

### Release (develop → main)

1. Add a CHANGELOG entry on develop (via a feature PR)
2. `gh pr create --base main --head develop --title "release: vX.Y.Z"`, or
   `uv run python scripts/release.py vX.Y.Z`, which opens the same PR and refuses
   (without committing or pushing) when `CHANGELOG.md` is dirty or local develop
   differs from `origin/develop`
3. Verify CI passes: `gh pr checks <PR#>`
4. Merge with **Create a merge commit** (NOT squash — squash breaks history sync)
5. `auto-release.yml` auto-creates tag + GitHub Release. It first checks that the
   PR's head is `develop` in this repository and that its merge commit has two
   parents, and refuses to tag anything else. The title must be exactly
   `release: vX.Y.Z`. If a later step fails, re-run the workflow: a tag that
   already names the merge commit is reused (H-0117)
6. `auto-release.yml` dispatches `release.yml` on the tag
   (`gh workflow run release.yml --ref vX.Y.Z -f tag=vX.Y.Z`), so the publish
   jobs run on `refs/tags/vX.Y.Z` and the `pypi` / `testpypi` environments can
   allow `v*` tags only. The build refuses a run on any other ref, restores no
   cache, and publishes to TestPyPI before PyPI (H-0146). To re-publish by hand,
   dispatch with the same `--ref` and `-f tag`
7. No post-release sync PR needed

### Branch rulesets and required checks (H-0146)

- `develop` and `main` are protected by the rulesets "Protect develop" and
  "Protect main": no deletion, no force push, changes only through a pull
  request, and two required checks, `CI (gate)` (`ci.yml`; passes only when
  every blocking job succeeded) and `validate` (`artifact-language.yml`).
- `develop` accepts squash merges only; `main` accepts merge commits only.
- A change that reached `main` alone (a security update, an urgent fix) comes
  back to `develop` through a squash pull request; resolve any conflict inside
  that pull request. The next release's merge commit joins the two histories.
- Dependabot opens version updates against `develop` after a 7-day cooldown
  (the `uv` lock and the pinned actions); security updates still target `main`.
- Every action is pinned to a commit SHA with its version in a comment, every
  checkout sets `persist-credentials: false`, and the `Workflow lint` job runs
  zizmor and actionlint over `.github/`.
- A special case that the rulesets refuse (for example a force push) is done
  by the maintainer turning the ruleset's enforcement off and on again.

### Maintainer run procedure

- Each PR gets a Codex review of its Proposal and of its implementation, run through lizy-reviewer, at most 3 rounds per run. APPROVE plus green CI means squash merge into develop without asking. Close linked Issues by hand, because develop is not the default branch.
- Stop rule: a round that finds a defect in the previous fix goes to the maintainer. An exhausted run goes to the maintainer, who may allow one narrow one-round fix check.
- Keep one Proposal (HISTORY PR) in flight at a time. Run training and pytest through heavy.sh.
- Release: confirm with the maintainer right before merging the release PR, because the PyPI publish is irreversible.
- Two machines (W and V): PRs that touch HISTORY.md are serialized across the machines. Hand a theme from one machine to the other with lizy_state checkpoint, release and resume, not by copying memory files.

### Commit Types

| Type | Description |
|------|-------------|
| `feat` | New feature |
| `fix` | Bug fix |
| `refactor` | Code restructuring (no behavior change) |
| `docs` | Documentation only |
| `test` | Adding or updating tests |
| `chore` | Maintenance tasks |
| `perf` | Performance improvement |
| `ci` | CI/CD changes |

## Quality Gates

All of these must pass before a PR can be merged:

```bash
make ci
```

This runs:

- `uv run ruff check .` — linting
- `uv run ruff format --check .` — formatting
- `uv run mypy lizyml/` — type checking
- `uv run pytest` — tests (80%+ coverage required)

## Dependencies

### Version-bound policy

Runtime dependencies declare a **lower bound only** (e.g. `pandas>=2.0`) — **no
upper caps**. LizyML already runs the current major releases (numpy 2.x,
pandas 3.x), so a conservative cap such as `pandas<3` would be regressive.
Forward compatibility is protected by CI rather than by pinning:

- **`Quality (3.10)` to `Quality (3.14)`** — the locked dependencies on each
  Python version the package metadata lists. Add a version to the `quality`
  matrix and to the classifiers in `pyproject.toml` together.
- **`Quality (latest deps, non-blocking)`** — a CI lane that resolves
  dependencies *upward* (`uv sync --upgrade`) and runs the suite. It is
  **non-blocking**: it surfaces an upstream breaking change (pandas / numpy /
  lightgbm) early without gating merges on a third-party regression.
- **`Quality (lowest-direct deps)`** — installs LizyML and every extra at
  their declared lower bounds without the lock (`uv pip install
  --resolution lowest-direct`), refuses unless each installed version equals
  its floor (`scripts/check_dependency_floors.py`), then runs the non-slow
  suite (BLUEPRINT §18.2, H-0126). Raising a floor means re-running this lane;
  `uv lock --check` in the `quality` lanes catches a `pyproject.toml` edit
  without `uv lock`.
- **`Smoke (<os>)`** — an OS matrix (ubuntu / windows / macos) running the
  file-I/O-sensitive subset to catch path / newline portability issues.

When the latest-deps lane goes red, fix forward (adapt the code) and bump
`uv.lock` — do **not** add an upper cap to silence it.

The H-0138 faithful-path oracles (`tests/test_features/data/h0138_oracle_pandas-<v>.json.gz`)
and H-0139 overlays (`h0139_overlay_pandas-<v>.json.gz`) exist per pandas
version. Every lane compares its own pandas version's files and fails
without them, except the latest-deps job: its pytest step sets
`LIZYML_H0138_ORACLE_MODE=latest-same-minor`, and only there (the test also
checks `GITHUB_JOB`) it compares the nearest older version of the same minor
and skips the model cases when numpy or lightgbm differ from the oracle's.
The terminal summary prints one `H-0138 oracle:` line naming what was
compared (H-0144). A new pandas minor stays red there until it is onboarded,
and so does a pandas the lock moves to:

1. In a worktree of `b297de4` (the code before H-0138), copy develop's
   `docs/audits/2026-10-h0138/{oracle,firing}` in, and in an environment with
   that pandas and the latest-deps lane's other dependencies (pyarrow
   included: it decides how pandas holds strings) run
   `PYTHONHASHSEED=0 PYTHONPATH=.:docs/audits/2026-10-h0138/firing python -B docs/audits/2026-10-h0138/oracle/make_oracle.py`
   twice; the two files must be byte-identical.
2. On develop, with that oracle in `tests/test_features/data/`, run
   `PYTHONHASHSEED=0 PYTHONPATH=.:docs/audits/2026-10-h0139/firing python -B docs/audits/2026-10-h0139/oracle/make_overlay.py`
   twice (byte-identical). The generator reads a frozen copy of the codec
   (`docs/audits/2026-10-i389/oracle/frozen_core/`) and refuses any other
   `lizyml` module, so the overlay never follows the code it checks.
3. Add the S set the generator prints to `S_NAMED` in
   `tests/test_features/test_h0138_faithful_oracle.py`.
4. Record both files with
   `python docs/audits/2026-10-i389/probes/write_provenance.py <version>=<python>,<numpy>,<lightgbm>,<pyarrow> ...`
   (all versions, so the record stays complete).
5. Run the oracle tests in that environment. If a case still disagrees, do not
   add the files: a new closed rule needs a Proposal. Never edit an oracle or
   an overlay to match the library.

When the lock moves numpy or lightgbm while pandas stays on a version that
already has files, the required lanes go red in strict mode
(`model_versions_match`). Re-capture that version's oracle with step 1, in
the new lock's environment, after reproducing the committed file byte for
byte in the old lock's environment (the control). Accept the new file only
when a field-by-field comparison finds no difference other than the `meta`
version that moved and `model_sha256`, the predictions (`pred_hex`) are
bit-identical, and the hash change is shown to come from the model text
format alone. Then regenerate the overlay (step 2) and require it
byte-identical, rewrite the record (step 4), and run the oracle tests in the
new lock's environment (step 5), stopping if a case disagrees. Any other
difference means
the dependency changed an answer: stop and decide it in a Proposal. #431
(`docs/audits/2026-11-i431/`) is the worked example.

Adding or removing a runtime dependency still requires a Change-Gate
proposal (see below).

## Spec-First Development

LizyML follows a **specification-first** workflow. Before implementing changes to:

- Public API (`Model` methods, Config, FitResult, PredictionResult, Artifacts)
- Split/leakage boundaries
- Export/simulate formats
- Persistence format

You **must** add a Proposal to `HISTORY.md` first.

### Proposal Template

```markdown
## H-XXXX: <Title>

- **ステータス**: Proposed
- **起票日**: YYYY-MM-DD
- **関連**: H-YYYY (if applicable)

### 目的
Why is this change needed?

### 変更内容
What will change? List affected files and behaviors.

### 影響範囲
Which modules, configs, or result shapes are affected?

### 互換性
Is this backward compatible? Does format_version need a bump?

### 代替案
What alternatives were considered and why rejected?

### 受け入れ基準（テスト観点）
What tests prove the change is correct?
```

The proposal must be **accepted** (reviewed) before implementation begins. Commit order: `docs(history): add proposal` → `feat/fix: implement` → `test: add tests`.

### Documentation Priority

When specifications conflict, priority is:

1. `BLUEPRINT.md` (structure, contracts, invariants)
2. `HISTORY.md` (proposals and decisions)
3. `CONTRIBUTING.md` (this file: workflow, release and review rules)
4. Implementation code

`PLAN.md` is a roadmap and status document, not a specification. Agent
instruction files (`CLAUDE.md`, `.claude/AGENTS.md`, `.claude/skills/`) are local
and not tracked in this public repository: they summarise the rules above for an
agent session and never override them (H-0117).

## Testing Requirements

- **Minimum 80% coverage** for all new code
- **Contract tests** for public API / Config / Result shape changes
- **Leak detection tests** for split / calibration changes (must include "should-fail" cases)
- **Reproducibility tests** with seed pinning for new features
- **A test named for an effect asserts it where it happens** (#270). If the name or
  docstring claims that training changes, a parameter reaches the Booster, a public
  `Model` method behaves a certain way, or an export loads back, observe that: the
  params `lgb.train` received (`tests/_train_spy.py`), the trained Booster, or what
  `Model.fit` / `predict` / `load` returned. A test of a helper is named for the helper
  and points at the boundary test in its docstring. A refusal test checks which gate
  refused when its input would trip another one too, and no assertion sits inside an
  `if` that skips it when the thing claimed is missing. To check a test, break the code
  it claims to cover and see it fail;
  `docs/audits/2026-09-defect-discovery/instruments/kill_producers.py` does that for
  `lgb.train`, `Model`'s public methods, metrics and splitters (`LIZYML_KILL=...`).

## Language Convention

- `BLUEPRINT.md`, `HISTORY.md`, `PLAN.md`, and the local agent instruction files: Japanese
- Code, docstrings, commit messages, PR descriptions: English

## Running Tests

```bash
uv run pytest                          # full suite
uv run pytest tests/test_metrics/      # single directory
uv run pytest -k "test_ece"            # by keyword
uv run pytest --cov=lizyml -q          # with coverage
```

## Adding a New Metric

1. Create a class inheriting `BaseMetric` in `lizyml/metrics/regression.py` or `classification.py`
2. Add a row `("metric_name", "<module>", "<ClassName>")` to the literal `_SCHEMA` in `lizyml/metrics/registry.py`, and add the name to the tasks it supports in `_TASK_METRICS` there (H-0131: the schema is checked once at import; adding a registry row changes a sealed registry, so it needs a Proposal)
3. Implement `__call__(self, y_true, y_pred) -> float`, `needs_proba`, `greater_is_better`
4. Add to the task whitelist in `lizyml/estimators/lgbm/metric_bridge.py` (if applicable as feval)
5. Add codegen implementation in `lizyml/codegen/templates.py` (if feval)
6. Add tests: correctness, boundary values, and `get_metric("name")` registry lookup
7. Update `docs/config-reference.md` metric table

## Adding a New Estimator

See [docs/add-estimator-guide.md](docs/add-estimator-guide.md) for the full checklist.

## Getting Help

- Open an [issue](https://github.com/nbx-liz/LizyML/issues) for bug reports or feature requests
- Check [docs/api.md](docs/api.md) for public API reference
- Check [docs/faq.md](docs/faq.md) for common questions
- Check `BLUEPRINT.md` for architectural context
- Check `HISTORY.md` for design decision history
