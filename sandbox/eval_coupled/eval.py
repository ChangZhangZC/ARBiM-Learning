"""Evaluate with both arms (16D) conditioning each wrist Flow."""
from sandbox.flow_eval import run_flow_eval


def main():
    run_flow_eval(arm_local=False)


if __name__ == "__main__":
    main()
