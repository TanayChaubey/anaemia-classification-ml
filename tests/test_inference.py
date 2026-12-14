import pytest

from src.inference import InputValidationError, parse_features

METADATA = {"features": ["HGB", "Gender"],
            "feature_types": {"HGB": "numeric", "Gender": "categorical"}}


def test_valid_and_missing_values():
    row = parse_features({"HGB": "11.7", "Gender": "F"}, METADATA)
    assert row.loc[0, "HGB"] == 11.7
    assert row.loc[0, "Gender"] == "F"
    assert parse_features({"HGB": "10"}, METADATA).loc[0, "HGB"] == 10.0


@pytest.mark.parametrize("values", [
    {}, {"HGB": "nan"}, {"HGB": "inf"}, {"HGB": "not-a-number"},
    {"HGB": "9", "unexpected": "value"}, {"HGB": ["9", "10"]},
])
def test_invalid_values_are_rejected(values):
    with pytest.raises(InputValidationError):
        parse_features(values, METADATA)
