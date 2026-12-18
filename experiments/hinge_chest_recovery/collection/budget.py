"""Collection budget counts saved successful recovery trajectories, not rollouts."""


def resolve_target(cli_target, dataset, grasp):
    target = dataset.get("target_success") if cli_target is None else cli_target
    if target is None:
        return None
    if type(target) is not int or target < 1:
        raise ValueError("target_success must be a positive integer or null")
    if not dataset.get("save_successful"):
        raise ValueError("target_success requires save_successful: true")
    if grasp.get("approach_only", False):
        raise ValueError("target_success cannot be used in approach_only diagnostic mode")
    return target


def collection_stats(results, episodes, max_attempts, target):
    successful = sum(ep["metadata"].get("recovery_success") is True for ep in episodes)
    recovery_attempts = sum("recovery_success" in item for item in results)
    recovery_successes = sum(item.get("recovery_success") is True for item in results)
    return {
        "attempts_completed": len(results),
        "max_env_episodes": max_attempts,
        "left_ood_episodes": sum("left" in item.get("ood_arms", ()) for item in results),
        "recovery_attempts": recovery_attempts,
        "recovery_successes": recovery_successes,
        "recovery_failures": recovery_attempts - recovery_successes,
        "recovery_success_rate": recovery_successes / recovery_attempts if recovery_attempts else None,
        "saved_episodes": len(episodes),
        "saved_successful": successful,
        "saved_failed": len(episodes) - successful,
        "target_success": target,
        "target_reached": successful >= target if target is not None else None,
    }


def stop_for_budget(stats):
    if stats["target_reached"]:
        return "target_success_reached"
    if stats["attempts_completed"] >= stats["max_env_episodes"]:
        return "max_env_episodes_reached"
    return None


def progress_line(stats, *, direct=False):
    target = stats["target_success"]
    count = str(stats["saved_successful"]) if target is None else f"{stats['saved_successful']}/{target}"
    rate = stats["recovery_success_rate"]
    rate_text = "N/A" if rate is None else f"{rate:.2%}"
    trigger = "Reset" if direct else f"Left OOD: {stats['left_ood_episodes']}"
    return (f"[COLLECTION] Attempt: {stats['attempts_completed']}/{stats['max_env_episodes']} | "
            f"{trigger} | Recovery failed: {stats['recovery_failures']} | "
            f"Successful data: {count} | Saved total: {stats['saved_episodes']} | "
            f"Recovery success rate: {rate_text}")
