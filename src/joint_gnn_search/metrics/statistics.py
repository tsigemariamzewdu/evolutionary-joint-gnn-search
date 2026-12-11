"""Predeclared paired non-parametric analysis for the comparative study."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
from scipy.stats import rankdata, wilcoxon


@dataclass(frozen=True)
class PairedWilcoxonResult:
    pairs: int
    statistic: float
    p_value: float
    median_difference: float
    rank_biserial: float
    adjusted_p_value: float | None = None
    outcome: str | None = None

    def to_dict(self) -> dict[str, float | int | str | None]:
        return asdict(self)


def paired_wilcoxon(
    proposed: Sequence[float],
    comparator: Sequence[float],
) -> PairedWilcoxonResult:
    """Two-sided paired Wilcoxon test with Pratt zero handling."""

    left = np.asarray(proposed, dtype=np.float64)
    right = np.asarray(comparator, dtype=np.float64)
    if left.ndim != 1 or right.ndim != 1 or left.shape != right.shape:
        raise ValueError("Paired samples must be one-dimensional and equally sized.")
    if left.size == 0:
        raise ValueError("Paired samples cannot be empty.")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Paired samples must contain only finite values.")
    differences = left - right
    nonzero = differences != 0
    if nonzero.any():
        test = wilcoxon(
            differences,
            zero_method="pratt",
            alternative="two-sided",
            method="auto",
        )
        ranks = rankdata(np.abs(differences[nonzero]), method="average")
        positive = float(ranks[differences[nonzero] > 0].sum())
        negative = float(ranks[differences[nonzero] < 0].sum())
        rank_biserial = (positive - negative) / (positive + negative)
        statistic = float(test.statistic)
        p_value = float(test.pvalue)
    else:
        statistic = 0.0
        p_value = 1.0
        rank_biserial = 0.0
    return PairedWilcoxonResult(
        pairs=int(left.size),
        statistic=statistic,
        p_value=p_value,
        median_difference=float(np.median(differences)),
        rank_biserial=rank_biserial,
    )


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Return Holm family-wise-error adjusted p-values in original order."""

    values = np.asarray(p_values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("p_values must be a finite one-dimensional sequence.")
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("p_values must lie in [0, 1].")
    order = np.argsort(values, kind="stable")
    adjusted = np.empty_like(values)
    running = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        running = max(running, (count - rank) * float(values[index]))
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def apply_holm_outcomes(
    results: Sequence[PairedWilcoxonResult],
    alpha: float = 0.05,
) -> list[PairedWilcoxonResult]:
    """Attach Holm p-values and Win/Tie/Loss symbols to one test family."""

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1).")
    adjusted = holm_adjust([result.p_value for result in results])
    output = []
    for result, adjusted_p in zip(results, adjusted):
        outcome = "="
        if adjusted_p < alpha and result.rank_biserial > 0:
            outcome = "+"
        elif adjusted_p < alpha and result.rank_biserial < 0:
            outcome = "-"
        output.append(
            PairedWilcoxonResult(
                **{
                    **result.to_dict(),
                    "adjusted_p_value": adjusted_p,
                    "outcome": outcome,
                }
            )
        )
    return output
