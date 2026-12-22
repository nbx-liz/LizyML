"""Calibration parameter preparation and fit-time cross-fit orchestration."""

from __future__ import annotations

import dataclasses
from typing import Any

import pandas as pd

from lizyml.config.schema import LizyMLConfig
from lizyml.core._model_param_checks import check_param_names, normalise_and_check
from lizyml.core.exceptions import ErrorCode, LizyMLError
from lizyml.core.param_domain import normalise_params
from lizyml.core.types.fit_result import FitResult

#: Calibration methods whose ``params`` reach LightGBM.
#:
#: ``IsotonicCalibrator`` trains a single-feature Booster, so its params go to
#: ``lgbm.train`` and an unknown name there is discarded in silence -- the same
#: defect the model surface has (H-0093). ``platt`` and ``beta`` fit with numpy
#: and scipy and never touch LightGBM, so checking their names against
#: LightGBM's registry would refuse legitimate configs. That split is scanned
#: rather than asserted: ``test_calibration_param_names.py`` walks
#: ``lizyml/calibration/`` and fails when a module that binds LightGBM is not
#: named here.
LGBM_BACKED_CALIBRATORS: frozenset[str] = frozenset({"isotonic"})


def check_calibration_param_names(calibration_cfg: Any) -> None:
    """Reject ``calibration.params`` names LightGBM would silently discard.

    A fourth route into the estimator, found by review after the first three
    were gated: ``cfg.calibration.params`` is merged over the calibrator's
    defaults and handed to ``lgbm.train``, so ``{"num_leave": 7}`` trains with
    the default ``num_leaves`` and reports success.

    Only the LightGBM-backed methods are checked; see
    ``LGBM_BACKED_CALIBRATORS``.

    It is also a fourth **layer**, and the same-layer rule applies to it: one
    parameter written twice under two spellings with different values is
    refused. Until this was wired, ``{"learning_rate": 0.001, "eta": 0.5}``
    sent both to the calibrator's ``lgbm.train``, which kept the canonical one
    in silence -- the shape H-0094 decision 6 declares against, on the one layer
    that had a name check and no identity check (H-0094 decision 7, found by the
    rounds 10-11 monitor).

    Args:
        calibration_cfg: ``cfg.calibration``, or ``None`` when the run is not
            calibrated.

    Raises:
        LizyMLError: with ``CONFIG_INVALID``, naming every offending name, and
            naming both spellings when one parameter is written twice.
    """
    if calibration_cfg is None:
        return
    method: str = getattr(calibration_cfg, "method", "")
    params = getattr(calibration_cfg, "params", None) or {}
    if not params:
        return

    if method not in LGBM_BACKED_CALIBRATORS:
        # H-0100: a calibrator that does not use LightGBM declares what it
        # accepts, and this refuses the rest before any training. Values are
        # normalised first (H-0095) -- the same form the calibrator and the
        # exported config.json receive. Until H-0100 these params were accepted
        # and ignored (#277). H-0131: an unregistered method (reachable only
        # through a config whose calibration was not validated) is refused as
        # `CALIBRATION_NOT_SUPPORTED`, as `get_calibrator` refuses it.
        from lizyml.calibration.registry import validate_calibrator_params

        normalised = normalise_params(dict(params), surface="calibration.params")
        validate_calibrator_params(method, normalised)
        return

    from lizyml.calibration.isotonic import CALIBRATOR_OWN_PARAM_NAMES
    from lizyml.estimators.lgbm.provider import LGBMProvider

    # The calibrator hardcodes LightGBM regardless of which estimator the model
    # uses, so the authority here is the LightGBM provider and not
    # ``get_provider(cfg.model)``.
    provider = LGBMProvider()
    check_param_names(
        provider,
        [("calibration.params", name) for name in params],
        model_name="lgbm",
        extra_accepted=CALIBRATOR_OWN_PARAM_NAMES,
    )
    normalise_and_check(provider, dict(params), surface="calibration.params")


def canonicalise_calibration_params(params: dict[str, Any]) -> dict[str, Any]:
    """Rewrite ``calibration.params`` names to the spellings the calibrator merges by.

    The calibrator merges the caller's parameters over its own defaults **by
    spelling** -- ``{**_ISOTONIC_DEFAULTS, **user}`` -- and those defaults are
    written in LightGBM's canonical names. So ``{"eta": 0.5}`` did not replace
    anything: the merged dict carried ``learning_rate: 0.03`` from the defaults
    *and* ``eta: 0.5`` from the caller, LightGBM resolved the two to one
    parameter and kept the canonical one, and the override was defeated in
    silence by the value it was written to override (H-0094 decision 8, review
    round 12). ``random_state`` was the same defect against the seed the facade
    supplies.

    The same-layer identity refusal does not reach this, and should not: the
    caller wrote the parameter **once**. The collision is between the caller's
    layer and the calibrator's defaults, so it is resolved by putting both in
    one spelling before they meet, rather than by teaching the calibrator about
    aliases -- ``lizyml/calibration/`` may not import ``lizyml/estimators/``.

    The calibrator's **own** parameters are left alone. ``num_boost_round`` is a
    LightGBM alias of ``num_iterations``, and canonicalising it would rename the
    key the calibrator pops for its boosting rounds; see
    ``CALIBRATOR_OWN_PARAM_NAMES``.

    Args:
        params: ``cfg.calibration.params``, as the caller wrote it.

    Returns:
        A new dict with every LightGBM-known name in its canonical spelling.
        When two of the caller's spellings canonicalise to one name they have
        already been refused unless they carry the same value, so the surviving
        entry means what both spellings meant.
    """
    if not params:
        return dict(params)

    from lizyml.calibration.isotonic import CALIBRATOR_OWN_PARAM_NAMES
    from lizyml.estimators.lgbm.provider import LGBMProvider

    # Normalised here as well as in `check_calibration_param_names`: that
    # one refuses, this one produces the dict the calibrator is actually
    # handed, and the calibrator reaches `lgbm.train` without passing the
    # other three surfaces. Normalisation is idempotent, so running it
    # twice costs a walk of a small dict and removes a route into training
    # that is normalised nowhere (H-0095).
    params = normalise_params(params, surface="calibration.params")
    canonical = LGBMProvider().canonical_param_names(params)
    return {
        name if name in CALIBRATOR_OWN_PARAM_NAMES else canonical[name]: value
        for name, value in params.items()
    }


def prepare_calibration_params(calibration_cfg: Any, *, seed: int) -> dict[str, Any]:
    """Return ``calibration.params`` in the form the calibrator is handed (H-0100).

    One function for both consumers -- the runtime cross-fit and the generated
    ``config.json`` -- so a retrained export rebuilds the calibrator with exactly
    the settings the fit used (H-0059).

    The preparation is per method:

    * Values are normalised for **every** calibrator (H-0095): the same accepted
      set, and a form ``json.dump`` can write.
    * LightGBM alias canonicalisation applies **only** to LightGBM-backed
      calibrators (H-0094 decision 8). Applied to ``platt`` or ``beta`` it would
      rename a setting before its consumer read it.
    * Isotonic inherits ``training.seed`` for its validation split when the params
      do not name one (H-0080).

    Args:
        calibration_cfg: ``cfg.calibration`` (not ``None``).
        seed: ``cfg.training.seed``.

    Returns:
        A new dict; empty when no params were written and none are implied.
    """
    method: str = calibration_cfg.method
    params = dict(calibration_cfg.params or {})
    if method in LGBM_BACKED_CALIBRATORS:
        prepared = canonicalise_calibration_params(params)
        prepared.setdefault("seed", seed)
        return prepared
    if not params:
        return {}
    return normalise_params(params, surface="calibration.params")


def run_calibration(
    cfg: LizyMLConfig, fit_result: FitResult, y: pd.Series
) -> FitResult:
    """Apply cross-fit calibration if configured. Returns updated FitResult."""
    if cfg.calibration is None:
        return fit_result

    if cfg.task != "binary":
        raise LizyMLError(
            code=ErrorCode.CALIBRATION_NOT_SUPPORTED,
            user_message=(
                f"Calibration is only supported for binary classification. "
                f"Got task='{cfg.task}'."
            ),
            context={"task": cfg.task},
        )

    from lizyml.calibration.cross_fit import cross_fit_calibrate
    from lizyml.calibration.registry import get_calibrator

    method = cfg.calibration.method
    # Prepared per method (H-0100): values normalised for every calibrator,
    # LightGBM aliases canonicalised only for the LightGBM-backed one, and
    # isotonic's seed inherited from training.seed (H-0080). export_code
    # prepares the generated config.json with the same function.
    cal_params = (
        prepare_calibration_params(cfg.calibration, seed=cfg.training.seed) or None
    )
    # Use raw scores (logits) for calibration (H-0030)
    cal_scores = (
        fit_result.oof_raw_scores
        if fit_result.oof_raw_scores is not None
        else fit_result.oof_pred
    )
    y_arr = y.to_numpy()
    # Reuse outer CV splits for calibration cross-fit (H-0058).
    # Calibration input is (oof_scores, y) only — no X leakage.
    cal_split_indices = fit_result.splits.outer
    calibration_result = cross_fit_calibrate(
        oof_scores=cal_scores,
        y=y_arr,
        calibrator_factory=lambda: get_calibrator(method, params=cal_params),
        split_indices=cal_split_indices,
        oof_pred=fit_result.oof_pred,
    )
    new_splits = dataclasses.replace(
        fit_result.splits,
        calibration=cal_split_indices,
    )
    return dataclasses.replace(
        fit_result,
        calibrator=calibration_result,
        splits=new_splits,
    )
