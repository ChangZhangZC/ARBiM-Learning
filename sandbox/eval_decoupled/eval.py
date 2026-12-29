"""Evaluate with only the matching arm (8D) conditioning each wrist Flow."""
from sandbox.flow_eval import run_flow_eval


def main():
    run_flow_eval(arm_local=True)


if __name__ == "__main__":
    main()
