"""Stage 3a: Per-type Temperature Scaling, Isotonic Regression, ECE, and Wilson LCB threshold fitting."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.optimize import minimize_scalar

from cmcv.schemas import ClaimType


def _clip_prob(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(p, eps, 1.0 - eps)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = _clip_prob(p)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def compute_ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width [0, 1] bins."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if len(p) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(p))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        avg_conf = float(np.mean(p[mask]))
        avg_acc = float(np.mean(y[mask]))
        ece += (cnt / n) * abs(avg_acc - avg_conf)
    return float(ece)


def wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    """Compute Wilson score lower confidence bound for binomial proportion."""
    if total <= 0:
        return 0.0
    p_hat = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = p_hat + z2 / (2.0 * total)
    margin = z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)
    return float(max(0.0, (center - margin) / denom))


def fit_wilson_lcb_threshold(
    scores: Sequence[float],
    labels: Sequence[int],
    target_precision: float = 0.95,
    z: float = 1.96,
    fallback_threshold: float = 0.70,
) -> float:
    """Select minimum threshold tau such that Wilson LCB on precision >= target_precision."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if len(s) == 0:
        return fallback_threshold
    candidates = sorted(set(float(v) for v in s))
    for thresh in candidates:
        mask = s >= thresh
        total = int(np.sum(mask))
        if total == 0:
            continue
        successes = int(np.sum(y[mask] == 1))
        if wilson_lower_bound(successes, total, z=z) >= target_precision:
            return float(thresh)
    return float(max(candidates[-1], fallback_threshold))


class TemperatureScaler:
    """Single-parameter logit temperature scaling T > 0 minimizing binary NLL."""

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = float(temperature)
        self.fitted = False

    def fit(self, probs: Sequence[float], labels: Sequence[int]) -> TemperatureScaler:
        p = np.asarray(probs, dtype=np.float64)
        y = np.asarray(labels, dtype=np.float64)
        if len(p) < 2 or len(np.unique(y)) < 2:
            self.temperature = 1.0
            self.fitted = True
            return self

        logits = _logit(p)

        def nll(temp: float) -> float:
            q = _clip_prob(_sigmoid(logits / max(1e-3, temp)))
            return float(-np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))

        res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
        self.temperature = float(res.x)
        self.fitted = True
        return self

    def transform(self, probs: Sequence[float] | float) -> np.ndarray | float:
        is_scalar = isinstance(probs, (int, float, np.floating))
        arr = np.atleast_1d(np.asarray(probs, dtype=np.float64))
        out = _sigmoid(_logit(arr) / max(1e-3, self.temperature))
        return float(out[0]) if is_scalar else out


class IsotonicCalibrator:
    """Non-parametric Pool Adjacent Violators (PAV) isotonic regression calibrator."""

    def __init__(self) -> None:
        self.x_knots: np.ndarray = np.array([0.0, 1.0], dtype=np.float64)
        self.y_vals: np.ndarray = np.array([0.0, 1.0], dtype=np.float64)
        self.fitted = False

    def fit(self, probs: Sequence[float], labels: Sequence[int]) -> IsotonicCalibrator:
        p = np.asarray(probs, dtype=np.float64)
        y = np.asarray(labels, dtype=np.float64)
        if len(p) == 0:
            self.fitted = True
            return self

        order = np.argsort(p, kind="mergesort")
        p_sorted = p[order]
        y_sorted = y[order]

        # Aggregate identical x values
        uniq_x, inv = np.unique(p_sorted, return_inverse=True)
        sums = np.bincount(inv, weights=y_sorted)
        counts = np.bincount(inv).astype(np.float64)

        # PAV algorithm
        blocks: list[list[float]] = [[float(s), float(c), float(x), float(x)] for s, c, x in zip(sums, counts, uniq_x, strict=True)]
        i = 0
        while i < len(blocks) - 1:
            mean_i = blocks[i][0] / blocks[i][1]
            mean_next = blocks[i + 1][0] / blocks[i + 1][1]
            if mean_i > mean_next:
                blocks[i][0] += blocks[i + 1][0]
                blocks[i][1] += blocks[i + 1][1]
                blocks[i][3] = blocks[i + 1][3]
                blocks.pop(i + 1)
                if i > 0:
                    i -= 1
            else:
                i += 1

        xs: list[float] = []
        ys: list[float] = []
        for s_val, c_val, x_min, x_max in blocks:
            val = float(max(0.0, min(1.0, s_val / c_val)))
            xs.append(x_min)
            ys.append(val)
            if x_max > x_min:
                xs.append(x_max)
                ys.append(val)

        self.x_knots = np.asarray(xs, dtype=np.float64)
        self.y_vals = np.asarray(ys, dtype=np.float64)
        self.fitted = True
        return self

    def transform(self, probs: Sequence[float] | float) -> np.ndarray | float:
        is_scalar = isinstance(probs, (int, float, np.floating))
        arr = np.atleast_1d(np.asarray(probs, dtype=np.float64))
        out = np.interp(arr, self.x_knots, self.y_vals)
        out = np.clip(out, 0.0, 1.0)
        return float(out[0]) if is_scalar else out


class PerTypeCalibrator:
    """Manages per-ClaimType calibrators for sigma+ and sigma- and Wilson LCB thresholds."""

    def __init__(self, method: str = "temperature") -> None:
        if method not in {"temperature", "isotonic"}:
            raise ValueError(f"Unsupported calibration method: {method}")
        self.method = method
        self.pos_calibrators: dict[ClaimType, TemperatureScaler | IsotonicCalibrator] = {}
        self.neg_calibrators: dict[ClaimType, TemperatureScaler | IsotonicCalibrator] = {}
        self.fitted_theta_plus: dict[ClaimType, float] = {}
        self.fitted_theta_minus: dict[ClaimType, float] = {}

    def _new_calibrator(self) -> TemperatureScaler | IsotonicCalibrator:
        return TemperatureScaler() if self.method == "temperature" else IsotonicCalibrator()

    def fit_type(
        self,
        claim_type: ClaimType,
        raw_sigma_plus: Sequence[float],
        pos_labels: Sequence[int],
        raw_sigma_minus: Sequence[float],
        neg_labels: Sequence[int],
        target_epsilon: float = 0.05,
        wilson_z: float = 1.96,
    ) -> dict[str, float]:
        """Fit positive/negative calibrators and Wilson LCB thresholds for one ClaimType."""
        pos_cal = self._new_calibrator().fit(raw_sigma_plus, pos_labels)
        neg_cal = self._new_calibrator().fit(raw_sigma_minus, neg_labels)
        self.pos_calibrators[claim_type] = pos_cal
        self.neg_calibrators[claim_type] = neg_cal

        cal_pos = pos_cal.transform(raw_sigma_plus)
        cal_neg = neg_cal.transform(raw_sigma_minus)

        theta_p = fit_wilson_lcb_threshold(
            cal_pos, pos_labels, target_precision=1.0 - target_epsilon, z=wilson_z
        )
        theta_m = fit_wilson_lcb_threshold(
            cal_neg, neg_labels, target_precision=1.0 - target_epsilon, z=wilson_z
        )
        self.fitted_theta_plus[claim_type] = theta_p
        self.fitted_theta_minus[claim_type] = theta_m

        return {
            "ece_pos_before": compute_ece(raw_sigma_plus, pos_labels),
            "ece_pos_after": compute_ece(cal_pos, pos_labels),
            "ece_neg_before": compute_ece(raw_sigma_minus, neg_labels),
            "ece_neg_after": compute_ece(cal_neg, neg_labels),
            "theta_plus": theta_p,
            "theta_minus": theta_m,
        }

    def calibrate_scores(
        self,
        claim_type: ClaimType,
        sigma_plus: float,
        sigma_minus: float,
    ) -> tuple[float, float]:
        """Calibrate dual scores while strictly preserving the (0.0, 0.0) unjudgeable invariant."""
        if sigma_plus == 0.0 and sigma_minus == 0.0:
            return 0.0, 0.0
        cal_p = sigma_plus
        cal_m = sigma_minus
        if claim_type in self.pos_calibrators and sigma_plus > 0.0:
            cal_p = float(self.pos_calibrators[claim_type].transform(sigma_plus))
        if claim_type in self.neg_calibrators and sigma_minus > 0.0:
            cal_m = float(self.neg_calibrators[claim_type].transform(sigma_minus))
        return max(0.0, min(1.0, cal_p)), max(0.0, min(1.0, cal_m))
