import numpy as np
import pytest

from experiments.hinge_chest_recovery.collection import storage
from experiments.hinge_chest_recovery.training.dataset import read_stage, validate_episode, CAMERAS, STATE


def episode(index, success):
    state = np.zeros((5, 16), dtype=np.float32)
    return {
        "metadata": {"episode_index": index, "recovery_success": success,
                     "anchor_left_joints": state[0, :7].copy(),
                     "right_hold_action": state[0, 8:].copy()},
        "observations": {STATE: state, **{
            key: np.full((5, 2, 2, 3), index, dtype=np.uint8) for key in CAMERAS}},
        "actions": np.zeros((4, 16), dtype=np.float32),
    }


def test_per_episode_files_are_exporter_compatible(tmp_path):
    store = storage.EpisodeStore(tmp_path / "staging", 30)
    store.append(episode(0, True))
    store.append(episode(4, False))
    assert len(store.paths()) == len(store.entries) == 2
    assert "observations" not in store.entries[0]
    for path, index in zip(store.paths(), (0, 4)):
        stage = read_stage(path)
        assert (stage["format_version"], stage["task"], stage["fps"]) == (1, "hinge_chest", 30)
        assert len(stage["episodes"]) == 1
        item = stage["episodes"][0]
        assert item["metadata"]["episode_index"] == index
        n, shapes = validate_episode(item)
        assert n == 4
        assert all(shape == (2, 2, 3) for shape in shapes.values())
        np.testing.assert_array_equal(item["observations"][CAMERAS[0]], index)
    assert not (tmp_path / "stage.npy").exists()


def test_failed_checkpoint_not_counted(tmp_path, monkeypatch):
    store = storage.EpisodeStore(tmp_path / "staging", 30)
    store.append(episode(0, True))

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(storage, "save_stage", fail)
    with pytest.raises(OSError):
        store.append(episode(1, True))
    assert len(store.entries) == len(store.paths()) == 1


def test_interrupted_next_write_retains_previous_file(tmp_path, monkeypatch):
    store = storage.EpisodeStore(tmp_path / "staging", 30)
    store.append(episode(2, True))

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(storage, "save_stage", interrupt)
    with pytest.raises(KeyboardInterrupt):
        store.append(episode(3, True))
    recovered = storage.EpisodeStore(store.directory, 30)
    recovered.refresh()
    assert recovered.entries == [{"metadata": {"recovery_success": True}}]
    assert len(recovered.paths()) == 1
    assert read_stage(recovered.paths()[0])["episodes"][0]["metadata"]["episode_index"] == 2


def test_interrupt_after_rename_before_progress(tmp_path):
    store = storage.EpisodeStore(tmp_path / "staging", 30)
    store.directory.mkdir()
    storage.save_stage(store.directory / "episode_000003.npy", [episode(3, True)], 30)
    (store.directory / "episode_000004.tmp").write_bytes(b"incomplete")
    assert store.entries == []
    store.refresh()
    assert store.entries == [{"metadata": {"recovery_success": True}}]
    assert len(store.paths()) == 1


def test_empty_run(tmp_path):
    store = storage.EpisodeStore(tmp_path / "staging", 30)
    store.refresh()
    assert store.entries == []
    assert not (tmp_path / "stage.npy").exists()


def test_existing_episode_not_overwritten(tmp_path):
    store = storage.EpisodeStore(tmp_path / "staging", 30)
    store.append(episode(0, True))
    with pytest.raises(FileExistsError):
        store.append(episode(0, False))
    assert read_stage(store.paths()[0])["episodes"][0]["metadata"]["recovery_success"] is True
