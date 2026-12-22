"""Estimator parameter names, ownership checks and overrides for the facade."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from lizyml.config.schema import LizyMLConfig
from lizyml.core.param_domain import normalise_params
from lizyml.core.types.task import TaskType


def check_param_values(
    params: dict[str, Any], origins: dict[str, str], *, model_name: str, task: TaskType
) -> None:
    """Check surviving values where their per-parameter origins are available."""
    if model_name != "lgbm":
        return
    from lizyml.core.exceptions import ErrorCode, LizyMLError
    from lizyml.estimators.lgbm.param_names import LGBM_CANONICAL_NAME
    from lizyml.estimators.lgbm.param_validation import (
        check_objective_compatible,
        resolve_user_metric,
    )

    for written, value in params.items():
        canonical = LGBM_CANONICAL_NAME.get(written, written)
        try:
            if canonical == "objective" and value is not None:
                check_objective_compatible(task, value)
            elif canonical == "metric":
                resolve_user_metric(value, task)
        except LizyMLError as error:
            if error.code != ErrorCode.CONFIG_INVALID:
                raise
            surface = origins[written]
            raise LizyMLError(
                code=error.code,
                user_message=f"{surface}: '{written}': {error.user_message}",
                debug_message=error.debug_message,
                cause=error,
                context={**error.context, "surface": surface, "parameter": written},
            ) from error


def check_param_names(
    provider: Any,
    named: Iterable[tuple[str, str]],
    *,
    model_name: str,
    extra_accepted: frozenset[str] = frozenset(),
) -> None:
    """Reject parameter names the estimator would silently discard (H-0093).

    LightGBM drops a name it does not know without raising -- and with the
    shipped ``verbose=-1`` it does not even warn -- so an unchecked typo yields
    a run that looks successful and in which the parameter did nothing. For a
    tuning dimension it is worse: the study explores an axis that cannot
    influence the score.

    This lives in the Facade rather than in ``config/``. ``ARCHITECTURE.md``'s
    layer DAG puts ``config/`` and ``estimators/`` both in Layer 1, and Layer 1
    may reference Layer 0 only, so the config layer cannot ask a provider what
    it accepts. The Facade is the first place the two legally meet.

    It is called at the point of use rather than at construction. A config
    handed to ``Model`` stays under the caller's reference and can be mutated
    afterwards, and ``best_model_params`` restored from an artifact are
    installed after ``__init__`` has run, so a construction-time check would
    pass over both. Firing on the way to the estimator also leaves
    ``Model.load()`` able to read back an artifact whose recorded config carries
    a name this gate would refuse.

    **What "covered" means here is enumerated, not asserted.** Three review
    rounds each falsified a prose claim about covering every route, and the
    first two were answered with another call site and another sentence. The
    population is instead a checked object: ``ESTIMATOR_ROUTES`` in
    ``tests/test_estimators/test_lightgbm_parameter_names.py`` lists every site
    in ``lizyml/`` that can put a parameter dict in front of the estimator, and
    its test fails both when a site is missing from the list and when the list
    names a site that no longer exists.

    The scan resolves LightGBM from each module's own imports and looks at the
    *producers* of a params dict as well as the adapter construction that
    consumes one. Both were fixes to false-clean scans, not refinements: the
    calibrator imports LightGBM as ``lgbm`` and was invisible while it handed
    ``calibration.params`` to a Booster, and a new caller of
    ``build_estimator_factory`` produced no detection at all. Both shapes are
    now exercised against injected sources rather than described.

    Args:
        provider: The ``EstimatorProvider`` about to receive these names.
        named: ``(surface, name)`` pairs, where *surface* is the
            user-facing location to quote back, e.g. ``model.params``.
        model_name: The estimator's name, for the message.
        extra_accepted: Names the *caller's own* surface consumes before the
            estimator sees them. The model surface has none -- its own
            namespace is the smart parameters, reported separately below --
            but the calibration surface pops four (H-0093). Passing them here
            keeps each surface's exceptions beside the code that pops them
            instead of accumulating in this function.

    Raises:
        LizyMLError: with ``CONFIG_INVALID``, naming every offending name and,
            for a smart parameter written where a native one belongs, the
            category it should have carried.
    """
    from lizyml.core.exceptions import ErrorCode, LizyMLError

    accepted: frozenset[str] = provider.accepted_model_param_names() | extra_accepted
    smart: frozenset[str] = provider.smart_param_names()

    unknown = [(surface, name) for surface, name in named if name not in accepted]
    if not unknown:
        return

    lines = []
    for surface, name in unknown:
        if name in smart:
            lines.append(
                f"  {surface}: '{name}' is a LizyML smart parameter, not a "
                f"native {model_name} parameter. Declare it with "
                f"category: smart, or set it directly on the model config."
            )
        else:
            lines.append(f"  {surface}: '{name}' is not a {model_name} parameter.")
    raise LizyMLError(
        code=ErrorCode.CONFIG_INVALID,
        user_message=(
            f"Unknown {model_name} parameter name(s):\n" + "\n".join(lines) + "\n"
            "An unrecognised name is discarded by the estimator without error, "
            "so it would have had no effect."
        ),
        context={
            "unknown": [{"surface": s, "name": n} for s, n in unknown],
            "model_name": model_name,
        },
    )


def model_space_names(
    cfg: LizyMLConfig,
    *,
    space: Mapping[str, Any] | None = None,
    surface: str = "tuning.optuna.space",
) -> list[tuple[str, str]]:
    """Return the ``category: model`` dimensions of a tuning search space.

    ``smart`` and ``training`` dimensions are LizyML's own namespaces and are
    never handed to the estimator as parameters, so they are out of scope.

    Args:
        cfg: The config, whose ``tuning.optuna.space`` is read when *space*
            is ``None``.
        space: A raw space of the same form to read instead -- a
            ``tune(space=...)`` declaration (H-0122 5.2-4).
        surface: Where the space was written, quoted back with each name.
    """
    if space is None:
        tuning = getattr(cfg, "tuning", None)
        optuna = getattr(tuning, "optuna", None) if tuning is not None else None
        space = getattr(optuna, "space", None) if optuna is not None else None
    out: list[tuple[str, str]] = []
    for dim_name, spec in (space or {}).items():
        category = spec.get("category", "model") if isinstance(spec, dict) else "model"
        if category == "model":
            out.append((surface, dim_name))
    return out


#: Native parameters that a ``training.*`` setting already controls.
#:
#: Each is one parameter under two names in two places -- LizyML's, and
#: LightGBM's -- so a config naming both has said one thing twice, and which
#: one applies is decided by machinery the caller cannot see. Measured before
#: this check (H-0094 decision 9, review round 13):
#:
#: * ``early_stopping_round``: the override reached ``lgb.train`` on every call
#:   and the callback built from ``training.early_stopping.rounds`` still
#:   decided when to stop -- ``rounds: 2`` with an override of ``10`` trained 3
#:   iterations. With the callback **off** it is not inert either: LightGBM
#:   honours the parameter itself, and LizyML has built no validation set, so
#:   the run dies with ``CONFIG_INVALID`` blaming the metric.
#: * ``seed``: the override wins, silently, over the ``training.seed`` the
#:   config states -- so a run's reproducibility control is not the one the
#:   config appears to declare.
#:
#: The values are the config paths, because the message has to name the place
#: the caller can change. The keys are canonical and expanded to every spelling
#: at check time; a literal-name check would refuse ``seed`` and admit
#: ``random_seed``, which refuses nothing.
TRAINING_MANAGED_PARAMS: dict[str, str] = {
    "early_stopping_round": "training.early_stopping.rounds",
    "seed": "training.seed",
}


def effective_early_stopping_rounds(
    cfg: LizyMLConfig, training_overrides: dict[str, Any] | None
) -> int | None:
    """The patience the trainer will actually use, or ``None`` when it is off.

    A tuning result's ``best_training_params`` can supply
    ``early_stopping_rounds``, and it does so **whether or not**
    ``training.early_stopping.enabled`` is set -- so a study can switch early
    stopping on for a config that disables it. Measured before this was one
    definition: with the config disabled and a tuned patience of 2, the
    conflict gate read only the config, admitted
    ``fit(params={"early_stopping_round": 10})``, and the callback stopped at 2
    while the override sat in the parameter dict doing nothing (H-0094 decision
    11, review round 15).

    This exists so the trainer and the gate cannot disagree about whether early
    stopping is on. Two readings of that question is what the defect was.
    """
    overrides = training_overrides or {}
    if "early_stopping_rounds" in overrides:
        return int(overrides["early_stopping_rounds"])
    if cfg.training.early_stopping.enabled:
        rounds: int = cfg.training.early_stopping.rounds
        return rounds
    return None


def tuned_validation_ratio(training_overrides: dict[str, Any] | None) -> float | None:
    """The inner-validation ratio a tuning result overrides, or ``None``.

    One definition with three readers: ``_build_train_components`` chooses the
    inner-validation strategy from it, and ``params_table`` / ``export_code``
    report it. Measured before this was one definition -- a
    ``category: training`` ``validation_ratio`` dimension with choice ``0.45``
    over a config of ``0.2``: the inner-validation factory was called with
    ``0.45`` and both reporting surfaces said ``0.2``, so ``export_code``
    generated a project holding out a different fraction than the run did
    (H-0094 decision 13, review round 16).

    Returns ``None`` -- meaning "no override, use the configured ratio" --
    rather than falling back to the config here, because the trainer's two
    branches are not the same call: an override goes through
    ``make_inner_valid_factory``, and its absence through
    ``build_inner_valid``, which also resolves explicit ``inner_valid`` config
    and the early-stopping-off case.
    """
    overrides = training_overrides or {}
    if "validation_ratio" not in overrides:
        return None
    return float(overrides["validation_ratio"])


def applied_training_overlay(
    training_overrides: dict[str, Any] | None,
) -> dict[str, Any]:
    """The training overlay as the fit applies it -- the record H-0109 persists.

    Training reads two names from a tuning result's ``best_training_params``
    and converts each as it reads it: the patience with ``int()``
    (:func:`effective_early_stopping_rounds`) and the ratio with ``float()``
    (:func:`tuned_validation_ratio`). The record holds the converted values,
    because those are what the fit used. Storing the raw overlay instead let a
    categorical choice of ``"0.45"`` or ``True`` -- which training accepts --
    be written to an artifact that ``Model.load()`` then refused (code review
    round 1). Any other name is not read by training (a search space naming
    one is refused before the study starts), so it is not recorded.
    """
    overrides = training_overrides or {}
    applied: dict[str, Any] = {}
    if "early_stopping_rounds" in overrides:
        applied["early_stopping_rounds"] = int(overrides["early_stopping_rounds"])
    ratio = tuned_validation_ratio(overrides)
    if ratio is not None:
        applied["validation_ratio"] = ratio
    return applied


def check_training_managed_space(
    provider: Any,
    cfg: LizyMLConfig,
    *,
    space: Mapping[str, Any] | None = None,
    surface: str = "tuning.optuna.space",
) -> None:
    """Refuse a search dimension for a parameter a ``training.*`` setting controls.

    The merged-dict check below runs inside ``_merge_params``, and **trial
    parameters overlay after that**, so a ``category: model`` dimension naming
    one of these was accepted, sampled, and trained. Measured over all seven
    spellings of both entries (H-0094 decision 10, review round 14): each study
    trained real boosters, returned a ``best_model_params`` carrying the name,
    and **the following ``fit()`` then refused it** -- a study whose result its
    own next step cannot consume.

    A comment on the merged-dict call claimed it "covers every input at once".
    That was true of the three inputs that meet in `_merge_params` and false of
    the fourth, which arrives later. Checked here, before the study starts, the
    way the other two space-level refusals are.

    *space* / *surface* check a ``tune(space=...)`` declaration instead of
    the config's space (H-0122 5.2-4), as :func:`model_space_names` reads it.
    """
    names = [name for _, name in model_space_names(cfg, space=space, surface=surface)]
    if names:
        check_training_managed_overrides(
            provider,
            dict.fromkeys(names),
            cfg,
            origins=dict.fromkeys(names, surface),
        )


def check_training_managed_overrides(
    provider: Any,
    params: dict[str, Any],
    cfg: LizyMLConfig,
    *,
    origins: dict[str, str] | None = None,
    training_overrides: dict[str, Any] | None = None,
) -> None:
    """Refuse a native parameter that a ``training.*`` setting already controls.

    This is the same policy the smart-managed check applies one layer over: the
    conflict is an error, not a silent substitution. It differs in *which* way
    the silence falls, and that difference is why refusing beats picking a
    winner -- ``early_stopping_round`` loses to the config, ``seed`` beats it.
    Nothing in the config says which.

    Only an **active** setting claims its parameter: ``training.early_stopping``
    claims ``early_stopping_round`` when it is enabled, and not otherwise.

    Args:
        provider: EstimatorProvider instance.
        params: The merged model params.
        cfg: The whole config, read for the ``training`` section.
        origins: ``{name: the input it came from}``, so the message can address
            the caller's own file or call rather than always saying
            ``model.params``.

    Raises:
        LizyMLError: with ``CONFIG_INVALID``, naming the parameter, the spelling
            written, and the ``training.*`` setting it collides with.
    """
    if not params:
        return
    from lizyml.core.exceptions import ErrorCode, LizyMLError

    training = getattr(cfg, "training", None)
    if training is None:
        return

    # Every spelling of each claimed parameter, derived from the provider
    # rather than listed: the protocol answers "which parameter does this name
    # identify", so inverting it over the accepted names gives the spellings
    # without this module knowing which estimator is in play.
    accepted = provider.accepted_model_param_names()
    spellings_of: dict[str, set[str]] = {}
    for name, canonical_name in provider.canonical_param_names(accepted).items():
        spellings_of.setdefault(canonical_name, set()).add(name)

    claimed: dict[str, str] = {}
    for canonical, config_path in TRAINING_MANAGED_PARAMS.items():
        if canonical == "early_stopping_round":
            # Asked of the **effective** setting, not of the config alone: a
            # tuning result can switch early stopping on for a config that
            # disables it, and reading only the config let that combination
            # through (H-0094 decision 11).
            if effective_early_stopping_rounds(cfg, training_overrides) is None:
                continue
        elif getattr(training, "seed", None) is None:
            continue
        for spelling in spellings_of.get(canonical, {canonical}):
            claimed[spelling] = config_path

    hits = [(name, claimed[name]) for name in params if name in claimed]
    if not hits:
        return

    origins = origins or {}
    lines = [
        f"  {origins.get(name, 'model.params')}: '{name}' is already set by "
        f"'{config_path}', and the estimator treats those as one parameter."
        for name, config_path in sorted(hits)
    ]
    raise LizyMLError(
        code=ErrorCode.CONFIG_INVALID,
        user_message=(
            "Parameter(s) already controlled by a training setting:\n"
            + "\n".join(lines)
            + "\nWhich value applies would depend on how LizyML builds the "
            "training call rather than on what you wrote. Set it in one place."
        ),
        context={
            "conflicts": [
                {
                    "surface": origins.get(name, "model.params"),
                    "name": name,
                    "config_path": config_path,
                }
                for name, config_path in sorted(hits)
            ]
        },
    )


def check_duplicate_space_dimensions(
    provider: Any,
    cfg: LizyMLConfig,
    *,
    space: Mapping[str, Any] | None = None,
    surface: str = "tuning.optuna.space",
) -> None:
    """Refuse two ``category: model`` dimensions that name one parameter.

    ``sample_params`` writes one key per dimension, so two dimensions spelling
    one LightGBM parameter put both spellings in the same trial dict. LightGBM
    resolves them to one parameter and prefers the canonical spelling, so the
    other dimension is sampled, optimised over, and **has no effect on any
    trial**. Measured before this check, with ``learning_rate`` and ``eta`` as
    two dimensions:

    ``lgb.train`` received both on every trial and trained at the
    ``learning_rate`` value; ``best_model_params`` recorded both, so the ``fit``
    afterwards carried the dead spelling too. Optuna ranked the trials on an
    axis that did nothing (H-0094 decision 8, review round 12, named by the
    rounds 11-12 monitor and reproduced before being fixed).

    This is the same-layer rule on the layer decision 6 had not reached: the
    space is one layer, and it was meeting itself. Unlike the dict surfaces
    there is **no equal-values escape** -- two dimensions sample independently,
    so naming one parameter twice is ambiguous whatever the bounds say.

    Distinct from #279, which is a dimension colliding with a *smart parameter*,
    and from #280, which is ``model.params`` colliding with one.

    Args:
        provider: EstimatorProvider instance.
        cfg: The whole config; the space is read through ``model_space_names``
            so this and the name check cannot disagree about which dimensions
            are the estimator's.
        space: A ``tune(space=...)`` declaration to check instead, in its
            raw form -- before resolution, which would keep one of the two
            spellings silently (H-0122 5.2-4).
        surface: Where the space was written, quoted in the message.

    Raises:
        LizyMLError: with ``CONFIG_INVALID``, naming the dimensions and the
            parameter they share.
    """
    names = [name for _, name in model_space_names(cfg, space=space, surface=surface)]
    if len(names) < 2:
        return
    from lizyml.core.exceptions import ErrorCode, LizyMLError

    canonical = provider.canonical_param_names(names)
    grouped: dict[str, list[str]] = {}
    for name in names:
        grouped.setdefault(canonical[name], []).append(name)

    conflicts = {
        parameter: written for parameter, written in grouped.items() if len(written) > 1
    }
    if not conflicts:
        return
    lines = [
        f"  {surface}: {sorted(written)} are dimensions for the one "
        f"parameter '{parameter}', so only one of them can reach the estimator."
        for parameter, written in sorted(conflicts.items())
    ]
    raise LizyMLError(
        code=ErrorCode.CONFIG_INVALID,
        user_message=(
            "Search space dimension(s) naming one parameter more than once:\n"
            + "\n".join(lines)
            + "\nThe other would be sampled and optimised over without "
            "affecting any trial."
        ),
        context={
            "conflicts": [
                {
                    "surface": surface,
                    "parameter": parameter,
                    "dimensions": sorted(written),
                }
                for parameter, written in sorted(conflicts.items())
            ]
        },
    )


def overlay_params(
    provider: Any, base: dict[str, Any], overlay: dict[str, Any]
) -> dict[str, Any]:
    """Overlay *overlay* onto *base* by parameter identity, not by spelling.

    ``{**base, **overlay}`` keeps both spellings when the two layers name one
    parameter differently, and the estimator then picks one of them -- measured
    on LightGBM: a canonical name in the lower layer beat an alias in the
    higher one, so the override silently lost. Dropping the losing spelling
    here means the estimator never sees the ambiguity, so the outcome does not
    depend on which spelling it happens to prefer.

    Args:
        provider: EstimatorProvider instance.
        base: The lower-priority layer.
        overlay: The higher-priority layer, which wins.

    Returns:
        A new dict; neither argument is modified.
    """
    if not overlay:
        return dict(base)
    canonical = provider.canonical_param_names([*base, *overlay])
    overlaid = {canonical[name] for name in overlay}
    merged = {
        name: value
        for name, value in base.items()
        if name in overlay or canonical[name] not in overlaid
    }
    merged.update(overlay)
    return merged


def check_duplicate_identities(
    provider: Any, params: dict[str, Any], *, surface: str
) -> None:
    """Refuse one layer naming a parameter under more than one spelling.

    ``{"objective": "binary", "application": "binary"}`` is one parameter
    written twice. **The values are not read** (H-0096).

    Until H-0096 this allowed the pair through when the two values were equal,
    which meant deciding *equal* for whatever a caller had written. That
    question has no closed domain -- an object may define ``__format__``,
    ``__eq__`` or ``tolist`` however it likes -- and rounds 18-26 of the H-0094
    review each found one more object inside it. Asking nothing about the values
    removes the question rather than bounding it.

    Three measurements support dropping the tolerance rather than repairing it,
    all recorded in H-0096: no pre-existing config or test in this repository
    reaches the tolerated branch; LightGBM itself warns on the duplicate whether
    or not the values agree, and resolves it by a precedence that does not
    depend on dictionary order; and of nine surveyed systems only the C
    preprocessor branches on agreement at all, comparing token sequences rather
    than values.

    So the refusal no longer rests on "which value applies is invisible" -- it
    is in fact decided, and LightGBM says so. It rests on the caller having
    written one setting twice, leaving LizyML nothing to say about which was
    meant.

    Raises:
        LizyMLError: with ``CONFIG_INVALID``, naming the spellings and values.
    """
    if not params:
        return
    from lizyml.core.exceptions import ErrorCode, LizyMLError

    canonical = provider.canonical_param_names(params)
    grouped: dict[str, dict[str, Any]] = {}
    for name, value in params.items():
        grouped.setdefault(canonical[name], {})[name] = value

    conflicts = {
        parameter: written for parameter, written in grouped.items() if len(written) > 1
    }
    if not conflicts:
        return
    # Spellings, not values. A spelling is a `str` key and always prints; a
    # value need not -- a Python `int` above `sys.get_int_max_str_digits()`
    # digits has no decimal text, and formatting one here turned the promised
    # `CONFIG_INVALID` into a bare `ValueError` (review round 27, reported
    # against the adapter helper and present here identically). The rule
    # decides on how many spellings were written, so reporting it must not
    # depend on the values either.
    lines = [
        f"  {surface}: '{parameter}' is set as {sorted(written)}, and the "
        "estimator treats those as one parameter."
        for parameter, written in sorted(conflicts.items())
    ]
    raise LizyMLError(
        code=ErrorCode.CONFIG_INVALID,
        user_message=(
            "Parameter(s) set more than once under different spellings:\n"
            + "\n".join(lines)
            + "\nWrite the parameter once, under one spelling."
        ),
        context={
            "conflicts": [
                {
                    "surface": surface,
                    "parameter": parameter,
                    "spellings": sorted(written),
                }
                for parameter, written in sorted(conflicts.items())
            ]
        },
    )


def normalise_and_check(
    provider: Any, params: dict[str, Any], *, surface: str
) -> dict[str, Any]:
    """Normalise one layer at its surface, then apply the same-layer rule.

    This is the single narrow point every parameter dict passes through, so it
    is where the domain is closed (H-0095). Normalisation runs **first**: the
    identity check compares values, and comparing plain values is the whole
    reason that comparison can be total. Callers must use the returned dict --
    the value the estimator is given has to be the value that was checked.

    Args:
        provider: the estimator provider, which owns the alias table.
        params: the parameters exactly as the caller wrote them.
        surface: the input they arrived through, named in any refusal.

    Returns:
        A new dict of plain values, ready to overlay or to train on.

    Raises:
        LizyMLError: with ``CONFIG_INVALID``, for a value outside the accepted
            set, or for one parameter written twice with different values.
    """
    normalised = normalise_params(params, surface=surface)
    check_duplicate_identities(provider, normalised, surface=surface)
    return normalised


def check_smart_managed_overrides(
    provider: Any,
    override: dict[str, Any] | None,
    smart: dict[str, Any],
    task: Any,
    *,
    surface: str,
) -> None:
    """Refuse an override of a name a smart parameter is going to overwrite.

    Smart resolution runs after the parameter dict is merged and its result
    wins, so ``fit(params={"num_leaves": 12})`` trains at whatever
    ``auto_num_leaves`` computes and reports nothing. Measured before this
    check: ``num_leaves=12`` trained at 32, ``min_data_in_leaf=3`` at 1, and
    ``scale_pos_weight=10`` at 0.935.

    The conflict is an error, not a silent substitution. ``Model._merge_params``
    applies it to every parameter layer -- ``model.params``, the provider's
    default fixed parameters, a tuning result's ``best_model_params`` and
    ``fit(params=)`` -- against the effective smart parameters (H-0121, #280).
    Before H-0121 ``model.params`` had only ``LGBMConfig``'s literal-string
    check, which refused 3 of the 18 spellings; ``config/`` cannot import
    ``estimators/`` under the layer rule and so cannot reach the alias table,
    which is why the check lives here. H-0099 also applies this authority to
    resolved tuning model dimensions before the study starts (#279).

    An earlier wording of this docstring said the config surface "is refused at
    parse time for three of the five", which is true of the smart parameters and
    false of the surface: it counted the three canonical names and not the
    fifteen spellings and targets that pass. A bound stated wider than it holds
    is the shape this PR is about (H-0094 decision 8, review round 12).

    Args:
        provider: EstimatorProvider instance.
        override: The ``fit()`` override, or ``None``.
        smart: Merged smart params, as they will be resolved.
        task: ML task type -- a smart parameter may write a native name for one
            task and not for another.
        surface: How to name the offending input in the message.

    Raises:
        LizyMLError: with ``CONFIG_INVALID``, naming every managed name given.
    """
    if not override:
        return
    from lizyml.core.exceptions import ErrorCode, LizyMLError

    managed: dict[str, tuple[str, str]] = provider.smart_managed_param_names(
        smart, task
    )
    hits = [(name, *managed[name]) for name in override if name in managed]
    if not hits:
        return

    lines = []
    for name, canonical, smart_name in hits:
        # An alias is the same parameter to the estimator, so say which one it
        # names -- otherwise the message talks about a name the user did not
        # write, or about one whose connection to theirs is invisible.
        subject = (
            f"'{name}'"
            if name == canonical
            else f"'{name}', which names '{canonical}',"
        )
        lines.append(
            f"  {surface}: {subject} is resolved from the smart parameter "
            f"'{smart_name}' and would be replaced, so setting it here would "
            f"have no effect. Disable 'model.{smart_name}' to set "
            f"'{canonical}' directly."
        )
    raise LizyMLError(
        code=ErrorCode.CONFIG_INVALID,
        user_message=(
            "Parameter name(s) managed by a smart parameter:\n" + "\n".join(lines)
        ),
        context={
            "managed": [
                {
                    "surface": surface,
                    "name": name,
                    "canonical": canonical,
                    "smart_param": smart_name,
                }
                for name, canonical, smart_name in hits
            ]
        },
    )
