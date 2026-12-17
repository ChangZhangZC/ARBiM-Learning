from types import SimpleNamespace
from experiments.hinge_chest_recovery.evaluation.display import EvaluationDisplay


def test_sample_uses_absolute_step_without_mutating_detector():
    calls = []
    recording = SimpleNamespace(on_sample=lambda *args, **kwargs: calls.append(args))
    display = EvaluationDisplay(recording, None, 0)
    sample = {"step": 0, "score": {"ready": False}}
    display.sample(250, sample["score"], sample, 1, 2.5)
    assert calls[0][0] == calls[0][2]["step"] == 250
    assert sample["step"] == 0
