import pytest
from experiments.hinge_chest_recovery.collection.budget import (
    resolve_target, collection_stats, stop_for_budget, progress_line,
)


def episode(success):
    return {"metadata": {"recovery_success": success}}


def test_cli_priority_and_old_config():
    dataset = {"save_successful": True}
    assert resolve_target(None, dataset, {}) is None
    dataset["target_success"] = 50
    assert resolve_target(None, dataset, {}) == 50
    assert resolve_target(10, dataset, {}) == 10


@pytest.mark.parametrize("target", [0, -1, True, 1.5, "50"])
def test_invalid_target(target):
    with pytest.raises(ValueError):
        resolve_target(None, {"target_success": target, "save_successful": True}, {})


def test_impossible_modes():
    with pytest.raises(ValueError, match="save_successful"):
        resolve_target(5, {"save_successful": False}, {})
    with pytest.raises(ValueError, match="approach_only"):
        resolve_target(5, {"save_successful": True}, {"approach_only": True})


def test_success_target_counts_only_saved_successes():
    results = [
        {"reason": "success"},
        {"ood_arms": ["left"], "recovery_success": False},
        {"ood_arms": ["left", "right"], "recovery_success": True},
        {"ood_arms": ["left"], "recovery_success": True},
    ]
    episodes = [episode(False), episode(True)]
    stats = collection_stats(results, episodes, 10, 2)
    assert stats["attempts_completed"] == 4
    assert stats["left_ood_episodes"] == 3
    assert stats["recovery_failures"] == 1
    assert stats["recovery_success_rate"] == 2/3
    assert stats["saved_successful"] == 1
    assert stats["saved_failed"] == 1
    assert stop_for_budget(stats) is None
    assert "Successful data: 1/2" in progress_line(stats)
    episodes.append(episode(True))
    assert stop_for_budget(collection_stats(results, episodes, 10, 2)) == "target_success_reached"


def test_attempt_limit_and_fixed_mode():
    results = [{"reason": "success"}] * 3
    for target in (None, 2):
        stats = collection_stats(results, [], 3, target)
        assert stop_for_budget(stats) == "max_env_episodes_reached"
        assert stats["recovery_success_rate"] is None
        assert stats["target_reached"] is (None if target is None else False)


def test_target_takes_precedence_if_both_limits_reached():
    stats = collection_stats([{"recovery_success": True}], [episode(True)], 1, 1)
    assert stop_for_budget(stats) == "target_success_reached"
