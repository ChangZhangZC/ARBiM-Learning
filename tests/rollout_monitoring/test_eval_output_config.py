"""YAML/CLI precedence tests; no simulator, CUDA, or model initialization."""
import pytest
from arbim.rollout.eval_geometry_flow import parse_args, resolve_output_options


def test_yaml_only():
    cfg = {"output": {"directory": "yaml_run", "live_view": True, "record_video": True}}
    assert resolve_output_options(parse_args([]), cfg) == ("yaml_run", True, True)


@pytest.mark.parametrize("flag, expected", [
    ("--no-live-view", (False, True)),
    ("--no-record-video", (True, False)),
])
def test_cli_disables_yaml(flag, expected):
    cfg = {"output": {"directory": "yaml_run", "live_view": True, "record_video": True}}
    assert resolve_output_options(parse_args([flag, "--output", "cli_run"]), cfg) == ("cli_run", *expected)


def test_cli_enables_yaml():
    cfg = {"output": {"directory": "yaml_run", "live_view": False, "record_video": False}}
    assert resolve_output_options(parse_args(["--live-view", "--record-video"]), cfg) == ("yaml_run", True, True)


def test_legacy_cli():
    assert resolve_output_options(parse_args(["--output", "old_run"]), {}) == ("old_run", False, False)


@pytest.mark.parametrize("cfg", [
    {}, {"output": None}, {"output": {"directory": ""}},
    {"output": {"directory": "run", "live_view": "false"}},
    {"output": {"directory": "run", "record_video": 1}},
])
def test_invalid_output(cfg):
    with pytest.raises(ValueError):
        resolve_output_options(parse_args([]), cfg)
