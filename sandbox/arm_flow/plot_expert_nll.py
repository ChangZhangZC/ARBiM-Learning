"""Plot expert NLL for the two independent arm-local checkpoints."""
from unittest.mock import patch

from scripts.geometry_flow import plot_expert_nll as baseline
from sandbox.arm_flow.local import LocalMonitor


def main():
    # Keep the baseline CLI, split checks, sampling schedule and plots identical.
    with patch.object(baseline, "GeometryMonitor", LocalMonitor):
        baseline.main()


if __name__ == "__main__":
    main()
