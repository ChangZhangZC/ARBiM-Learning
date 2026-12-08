"""Regression coverage for the expert NLL CLI episode selection."""
import pytest
from scripts.geometry_flow.plot_expert_nll import parse_calibration_ids


@pytest.mark.parametrize("raw,expected", [
    ("40:50", list(range(40, 50))),
    ("0:100", list(range(100))),
    (" 40:50 ", list(range(40, 50))),
    ("[40,41,42]", [40, 41, 42]),
])
def test_cli_episode_selection(raw, expected):
    assert parse_calibration_ids(raw, 100) == expected


@pytest.mark.parametrize("raw", ["all", "", "50:40", "40:101", "[]", "[40,40]", "[100]", "2450"])
def test_invalid_cli_episode_selection(raw):
    with pytest.raises(ValueError):
        parse_calibration_ids(raw, 100)
