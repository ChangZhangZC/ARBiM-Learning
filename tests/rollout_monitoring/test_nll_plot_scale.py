"""Keep the V1 video scale independent of far-away OOD limits."""
import numpy as np
import pytest
from arbim.rollout.monitoring.visualization import _nll_bounds, _history_plot


def test_v1_score_only_bounds():
    values = [(112, 100.), (128, 110.)]
    assert _nll_bounds(values, 1000., include_limit_in_scale=False) == (99., 111.)
    assert _nll_bounds(values, 1000.) == (28., 1072.)


@pytest.mark.parametrize("limit, visible", [(1000., False), (0., False), (105., True)])
def test_threshold_line_only_in_visible_range(monkeypatch, limit, visible):
    cv2 = pytest.importorskip("cv2")
    lines = []
    monkeypatch.setattr(cv2, "line", lambda *args, **kwargs: lines.append(args))
    canvas = np.zeros((142, 550, 3), dtype=np.uint8)
    _history_plot(canvas, {"left": [(112, 100.), (128, 110.)]},
                  "left", 128, 0, 0, 550, 142, limit,
                  include_limit_in_scale=False)
    assert bool(lines) is visible
