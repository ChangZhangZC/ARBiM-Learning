import pytest

from experiments.hinge_chest_recovery.evaluation.evaluate import resolve_control_mode


@pytest.mark.parametrize("configured, expected", [(True, True), (False, False), (None, True)])
def test_control_mode_preserves_yaml(configured, expected, capsys):
    cfg = {"frequency": 30, "realtime": True}
    if configured is not None:
        cfg["async_control"] = configured
    resolve_control_mode(cfg)
    assert cfg["async_control"] is expected
    assert cfg["frequency"] == 30
    assert cfg["realtime"] is True
    log = capsys.readouterr().out
    assert f"[CONTROL] async_control={expected}" in log
    assert ("synchronous control waits for convergence" in log) is (not expected)


@pytest.mark.parametrize("invalid", ["true", 1, None])
def test_control_mode_rejects_non_boolean(invalid):
    with pytest.raises(ValueError, match="async_control"):
        resolve_control_mode({"frequency": 30, "async_control": invalid})
