"""Input parsing and validation shared by the browser interface."""
from __future__ import annotations

import math

import pandas as pd


class InputValidationError(ValueError):
    """Raised for a malformed prediction request (safe to display to the user)."""


def parse_features(values: dict, metadata: dict) -> pd.DataFrame:
    features = metadata.get("features")
    kinds = metadata.get("feature_types")
    if not isinstance(features, list) or not features or not isinstance(kinds, dict):
        raise ValueError("Model metadata is incomplete.")
    unknown = set(values) - set(features)
    if unknown:
        raise InputValidationError("Unrecognized feature fields: " + ", ".join(sorted(unknown)))
    parsed = {}
    nonempty = 0
    for feature in features:
        raw = values.get(feature, "")
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            parsed[feature] = None
            continue
        if isinstance(raw, (dict, list, tuple)):
            raise InputValidationError(f"{feature}: expected a single value.")
        raw = str(raw).strip()
        if len(raw) > 100:
            raise InputValidationError(f"{feature}: value is too long.")
        if kinds.get(feature) == "numeric":
            try:
                number = float(raw)
            except (ValueError, OverflowError):
                raise InputValidationError(f"{feature}: enter a valid number.") from None
            if not math.isfinite(number):
                raise InputValidationError(f"{feature}: enter a finite number.")
            parsed[feature] = number
        elif kinds.get(feature) == "categorical":
            parsed[feature] = raw
        else:
            raise ValueError("Model metadata has an invalid feature type.")
        nonempty += 1
    if not nonempty:
        raise InputValidationError("Provide at least one feature value.")
    return pd.DataFrame([parsed], columns=features)
