"""Versioned deterministic scoring contracts for benchmark evaluation.

The built-in exact-match scorer measures string agreement only. The optional
numeric scorer is limited to explicit, identical units and absolute tolerance;
it is not a general semantic or scientific correctness metric.
"""

from __future__ import annotations

import hashlib
import inspect
import math
import re
from collections.abc import Callable
from dataclasses import dataclass

from aviy.evaluation.benchmarks import normalize_for_comparison

_NUMERIC_VALUE = re.compile(
    r"^([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)\s+([A-Za-z][A-Za-z0-9_./%-]*)$"
)


@dataclass(frozen=True)
class ScorerContract:
    scorer_id: str
    version: str
    metric_name: str
    interpretation: str
    limitations: tuple[str, ...]
    implementation_sha256: str
    unit: str | None = None
    absolute_tolerance: float | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.scorer_id,
            "version": self.version,
            "metric_name": self.metric_name,
            "interpretation": self.interpretation,
            "limitations": list(self.limitations),
            "implementation_sha256": self.implementation_sha256,
            "unit": self.unit,
            "absolute_tolerance": self.absolute_tolerance,
        }


def _fingerprint(function: Callable[..., object], parameters: str) -> str:
    source = inspect.getsource(function)
    return hashlib.sha256((parameters + "\\n" + source).encode("utf-8")).hexdigest()


def _exact_match(prediction: str, expected: str, **_: object) -> bool:
    return normalize_for_comparison(prediction) == normalize_for_comparison(expected)


def _parse_numeric_unit(value: str, expected_unit: str) -> float:
    match = _NUMERIC_VALUE.fullmatch(value.strip())
    if match is None or match.group(2) != expected_unit:
        raise ValueError("Numeric scorer requires an unambiguous number and exact unit")
    number = float(match.group(1))
    if not math.isfinite(number):
        raise ValueError("Numeric scorer rejects non-finite values")
    return number


def _numeric_tolerance(
    prediction: str,
    expected: str,
    *,
    unit: str | None = None,
    absolute_tolerance: float | None = None,
) -> bool:
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("Numeric scorer requires an explicit unit")
    if (
        isinstance(absolute_tolerance, bool)
        or not isinstance(absolute_tolerance, (int, float))
        or not math.isfinite(absolute_tolerance)
        or absolute_tolerance < 0
    ):
        raise ValueError("Numeric scorer requires a finite non-negative tolerance")
    predicted_value = _parse_numeric_unit(prediction, unit)
    expected_value = _parse_numeric_unit(expected, unit)
    return abs(predicted_value - expected_value) <= absolute_tolerance


def get_scorer_contract(
    scorer_id: str = "normalized_exact_match",
    version: str = "1",
    *,
    unit: str | None = None,
    absolute_tolerance: float | None = None,
) -> ScorerContract:
    """Resolve only known, explicitly versioned scorer contracts."""
    if scorer_id == "normalized_exact_match" and version == "1":
        if unit is not None or absolute_tolerance is not None:
            raise ValueError("Exact-match scorer does not accept numeric parameters")
        function = _exact_match
        return ScorerContract(
            scorer_id=scorer_id,
            version=version,
            metric_name="normalized_exact_match_rate",
            interpretation="Fraction of predictions equal to expected strings after NFC, casefold, and whitespace normalization.",
            limitations=(
                "Measures normalized string agreement only",
                "Does not establish reasoning, factuality, safety, calibration, or instruction-following quality",
            ),
            implementation_sha256=_fingerprint(
                function,
                "normalized_exact_match:v1\\n" + inspect.getsource(normalize_for_comparison),
            ),
        )
    if scorer_id == "numeric_absolute_tolerance" and version == "1":
        if not isinstance(unit, str) or not unit.strip() or unit != unit.strip():
            raise ValueError("Numeric scorer requires an explicit unit")
        if (
            isinstance(absolute_tolerance, bool)
            or not isinstance(absolute_tolerance, (int, float))
            or not math.isfinite(absolute_tolerance)
            or absolute_tolerance < 0
        ):
            raise ValueError("Numeric scorer requires a finite non-negative tolerance")
        function = _numeric_tolerance
        parameter_text = (
            f"numeric_absolute_tolerance:v1:{unit}:{absolute_tolerance!r}\\n"
            + inspect.getsource(_parse_numeric_unit)
        )
        return ScorerContract(
            scorer_id=scorer_id,
            version=version,
            metric_name="numeric_within_absolute_tolerance_rate",
            interpretation=f"Fraction of numeric predictions within absolute tolerance {absolute_tolerance!r} in unit {unit}.",
            limitations=(
                "Requires one unambiguous numeric value followed by the exact declared unit",
                "Does not perform unit conversion or semantic interpretation",
                "Does not establish scientific or general factual correctness",
            ),
            implementation_sha256=_fingerprint(function, parameter_text),
            unit=unit,
            absolute_tolerance=float(absolute_tolerance),
        )
    raise ValueError(f"Unsupported scorer contract: {scorer_id}@{version}")


def score_prediction(
    scorer_id: str,
    version: str,
    prediction: str,
    expected: str,
    *,
    unit: str | None = None,
    absolute_tolerance: float | None = None,
) -> bool:
    if not isinstance(prediction, str) or not isinstance(expected, str):
        raise TypeError("Scorer inputs must be strings")
    contract = get_scorer_contract(
        scorer_id, version, unit=unit, absolute_tolerance=absolute_tolerance
    )
    if scorer_id == "normalized_exact_match":
        return _exact_match(prediction, expected)
    return _numeric_tolerance(
        prediction,
        expected,
        unit=contract.unit,
        absolute_tolerance=contract.absolute_tolerance,
    )
