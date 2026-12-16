import numpy as np
import pytest

from experiments.hinge_chest_recovery.collection import storage


def episode(index, success):
    return {
        "metadata": {"episode_index": index, "recovery_success": success},
        "observations": {"rgb": np.full((3, 2, 2, 3), index, dtype=np.uint8)},
        "actions": np.zeros((2, 16), dtype=np.float32),
    }


def test_checkpoint_and_final_schema(tmp_path):
    store = storage.EpisodeStore(tmp_path / "stage.npy", 30)
    store.append(episode(0, True))
    store.append(episode(4, False))
    assert len(store.paths()) == len(store.entries) == 2
    assert "observations" not in store.entries[0]
    assert not store.stage_path.exists()
    part = np.load(store.paths()[0], allow_pickle=True).item()
    assert part["episodes"][0]["metadata"]["episode_index"] == 0
    store.finalize()
    result = np.load(store.stage_path, allow_pickle=True).item()
    assert (result["format_version"], result["task"], result["fps"]) == (1, "hinge_chest", 30)
    assert [e["metadata"]["episode_index"] for e in result["episodes"]] == [0, 4]
    np.testing.assert_array_equal(result["episodes"][1]["observations"]["rgb"], 4)
    store.cleanup()
    assert not store.parts.exists()
    assert store.stage_path.exists()


def test_failed_checkpoint_not_counted(tmp_path, monkeypatch):
    store = storage.EpisodeStore(tmp_path / "stage.npy", 30)
    store.append(episode(0, True))

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(storage, "save_stage", fail)
    with pytest.raises(OSError):
        store.append(episode(1, True))
    assert len(store.entries) == len(store.paths()) == 1


def test_interrupted_finalization_keeps_parts(tmp_path, monkeypatch):
    store = storage.EpisodeStore(tmp_path / "stage.npy", 30)
    store.append(episode(2, True))
    original = storage.save_stage

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(storage, "save_stage", interrupt)
    with pytest.raises(KeyboardInterrupt):
        store.finalize()
    assert len(store.paths()) == 1
    assert not store.stage_path.exists()
    # A fresh process can recover the committed checkpoint.
    monkeypatch.setattr(storage, "save_stage", original)
    recovered = storage.EpisodeStore(store.stage_path, 30)
    recovered.refresh()
    assert recovered.entries == [{"metadata": {"recovery_success": True}}]
    recovered.finalize()
    assert recovered.stage_path.exists()


def test_interrupt_after_rename_before_progress(tmp_path):
    store = storage.EpisodeStore(tmp_path / "stage.npy", 30)
    store.parts.mkdir()
    storage.save_stage(store.parts / "episode_000003.npy", [episode(3, True)], 30)
    assert store.entries == []
    store.refresh()
    assert store.entries == [{"metadata": {"recovery_success": True}}]
    store.finalize()
    assert len(np.load(store.stage_path, allow_pickle=True).item()["episodes"]) == 1


def test_empty_run(tmp_path):
    store = storage.EpisodeStore(tmp_path / "stage.npy", 30)
    store.finalize()
    store.cleanup()
    assert np.load(store.stage_path, allow_pickle=True).item()["episodes"] == []
