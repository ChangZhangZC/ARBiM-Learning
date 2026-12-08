import csv
import numpy as np
import pytest

from experiments.geometry_flow.fixed_probe_raw.plot_normalized_time import (
    normalize_time, load_series, plot_normalized_time,
)


def test_normalize_only_time():
    np.testing.assert_allclose(normalize_time([0,2,4]),[0,50,100])
    np.testing.assert_allclose(normalize_time([0,1,8]),[0,12.5,100])
    np.testing.assert_allclose(normalize_time([0]),[0])
    for bad in ([],[1,2],[0,0],[0,np.nan]):
        with pytest.raises(ValueError):
            normalize_time(bad)


def test_existing_csv(tmp_path):
    path=tmp_path/"point_depth.csv"
    with path.open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["episode","side","point","frame","time_s","u","v","raw_relative_depth"])
        for ep,times in ((0,[0,2,4]),(1,[0,3,9])):
            for frame,(t,v) in enumerate(zip(times,[1.2,"",.3])):
                w.writerow([ep,"left","p1",frame,t,.2,.3,v])
    groups,clocks=load_series(path)
    np.testing.assert_allclose(groups["left","p1"][0][0],[0,50,100])
    np.testing.assert_allclose(groups["left","p1"][1][0],[0,100/3,100])
    for progress,values in groups["left","p1"].values():
        np.testing.assert_allclose(values,[1.2,np.nan,.3],equal_nan=True)
    assert clocks[1][-1]==9
    pytest.importorskip("matplotlib")
    plot_normalized_time(tmp_path)
    out=tmp_path/"inter_episode_normalized_time"
    assert (out/"left_p1.png").stat().st_size>1000
    assert (out/"summary.json").is_file()
    with pytest.raises(FileExistsError):
        plot_normalized_time(tmp_path)
