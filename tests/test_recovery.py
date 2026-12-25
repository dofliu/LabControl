"""自動復原檔的格式、鎖定與留下的檔案；不需要圖形介面。"""

import dataclasses
import os
from pathlib import Path

import pytest

from labcontrol.apps.panelfile import load_panel
from labcontrol.apps.recovery import (
    SUFFIX,
    Origin,
    RecoveryError,
    RecoveryStore,
    Snapshot,
    dump_snapshot,
    parse_snapshot,
)
from labcontrol.blocks.library import load_library
from labcontrol.core.files import FileLock, fingerprint, fingerprint_of
from labcontrol.core.modelfile import dump_model, load_model

ROOT = Path(__file__).parent
MOTOR = sorted((ROOT.parent / "examples").glob("**/*.lcpanel"))[0].with_suffix(".lcmodel")
REGISTRY = load_library()


def snapshot_of(path, **changes):
    values = {
        "model": load_model(path, REGISTRY),
        "panel": load_panel(path.with_suffix(".lcpanel")),
        "model_origin": Origin(path, fingerprint(path), True),
        "panel_origin": Origin(path.with_suffix(".lcpanel"), "舊", False),
    }
    return Snapshot(**values | changes)


def content(snapshot):
    model = snapshot.model
    text = dump_model(model.model, model.settings)
    return text, model.upgraded_from, snapshot.panel, snapshot.model_origin, snapshot.panel_origin


# --- 不需要圖形介面的部分 ---


def test_a_snapshot_is_restored_completely():
    for changes in (
        {},
        {"model_origin": Origin(None, None, True), "panel_origin": Origin()},
        {"model": dataclasses.replace(load_model(MOTOR, REGISTRY), upgraded_from=1)},
    ):
        before = snapshot_of(MOTOR, **changes)
        text = dump_snapshot(before)
        after = parse_snapshot(text, REGISTRY)
        assert content(after) == content(before)
        assert dump_snapshot(after) == text


def test_relative_paths_are_stored_as_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    before = snapshot_of(MOTOR, model_origin=Origin(Path("a.lcmodel"), "x", True))
    after = parse_snapshot(dump_snapshot(before), REGISTRY)
    assert after.model_origin.path == tmp_path / "a.lcmodel"


def test_damaged_snapshots_are_refused():
    text = dump_snapshot(snapshot_of(MOTOR))
    for bad in (
        text[: len(text) // 2],
        text.replace('"format_version": 1', '"format_version": 99', 1),
        text.replace('"digest"', '"別的"', 1),
        text.replace('"panel": {"lines": [', '"panel": {"lines": [1, ', 1),
    ):
        assert bad != text
        with pytest.raises(RecoveryError):
            parse_snapshot(bad, REGISTRY)


def test_unsaved_includes_files_changed_or_deleted_later(tmp_path):
    path = tmp_path / "a"
    path.write_bytes(b"1")
    origin = Origin(path, fingerprint(path))
    assert fingerprint(path) == fingerprint_of(b"1") and not origin.unsaved
    assert Origin(path, fingerprint(path), True).unsaved
    path.write_bytes(b"2")
    assert origin.unsaved
    path.unlink()
    assert fingerprint(path) is None and origin.unsaved
    assert fingerprint(tmp_path) == ""  # 存在但讀不到內容，和不存在不同
    assert Origin(None, None, True).unsaved and not Origin().unsaved


def test_the_lock_is_exclusive_and_ends_with_release(tmp_path):
    path = tmp_path / "a.lock"
    lock = FileLock(path)
    with pytest.raises(OSError):
        FileLock(path)
    lock.release(remove=False)
    assert path.exists()
    lock = FileLock(path)
    lock.release(remove=True)
    lock.release(remove=True)
    assert not path.exists()


def test_a_store_keeps_one_file_and_cleans_up(tmp_path):
    folder = tmp_path / "還沒有" / "recovery"
    store = RecoveryStore(folder)
    assert list(store.leftovers()) == []
    store.clear()
    store.write(snapshot_of(MOTOR))
    (first,) = folder.glob(f"*{SUFFIX}")
    store.write(snapshot_of(MOTOR, model_origin=Origin(None, None, True)))
    assert list(folder.glob(f"*{SUFFIX}")) == [first] and "null" in first.read_text("utf-8")
    assert list(RecoveryStore(folder).leftovers()) == []  # 還在使用，不可被取走
    store.clear()
    assert list(folder.iterdir()) == []
    store.write(snapshot_of(MOTOR))
    assert not first.exists()  # 重新開始時使用新的名稱
    store.clear()


def abandon(store):
    """如同程式被強制結束：作業系統解除鎖定，檔案都留著。"""
    path = store._path
    store._lock.release(remove=False)
    store._path = store._lock = None
    return path


def test_leftovers_are_given_newest_first_and_only_once(tmp_path):
    paths = []
    for n in range(3):
        store = RecoveryStore(tmp_path)
        store.write(snapshot_of(MOTOR))
        paths.append(abandon(store))
        os.utime(paths[-1], (1000 + n, 1000 + n))
    items = RecoveryStore(tmp_path).leftovers()
    first = next(items)
    assert first.path == paths[2] and first.time.timestamp() == 1002
    # 另一個視窗同時檢查時，略過正在處理的那一份。
    assert [x.path for x in RecoveryStore(tmp_path).leftovers()] == [paths[1], paths[0]]
    first.discard()
    assert next(items).path == paths[1]
    items.close()
    assert sorted(tmp_path.glob(f"*{SUFFIX}")) == sorted(paths[:2])
    assert not paths[2].with_suffix(".lock").exists()
    assert paths[1].with_suffix(".lock").exists()  # 復原檔還在，其他視窗可能正要鎖定
    assert [x.path for x in RecoveryStore(tmp_path).leftovers()] == [paths[1], paths[0]]


def test_a_leftover_handled_by_another_window_in_the_meantime(tmp_path, monkeypatch):
    store = RecoveryStore(tmp_path)
    store.write(snapshot_of(MOTOR))
    path = abandon(store)

    def late(lock):
        path.unlink()  # 列出檔案之後、鎖定之前，另一個視窗剛好處理完
        return FileLock(lock)

    monkeypatch.setattr("labcontrol.apps.recovery.FileLock", late)
    assert list(RecoveryStore(tmp_path).leftovers()) == [] and list(tmp_path.iterdir()) == []


def test_a_failed_first_write_leaves_nothing(tmp_path, monkeypatch):
    def broken(*_):
        raise OSError(28, "磁碟已滿")

    store = RecoveryStore(tmp_path)
    monkeypatch.setattr("labcontrol.core.files.os.replace", broken)
    with pytest.raises(RecoveryError, match="磁碟已滿"):
        store.write(snapshot_of(MOTOR))
    assert list(tmp_path.iterdir()) == []
    monkeypatch.undo()
    store.write(snapshot_of(MOTOR))
    before = store._path.read_bytes()
    monkeypatch.setattr("labcontrol.core.files.os.replace", broken)
    with pytest.raises(RecoveryError):
        store.write(snapshot_of(MOTOR, panel_origin=Origin()))
    assert store._path.read_bytes() == before  # 先前的復原檔仍在
    monkeypatch.undo()
    store.clear()


def test_a_folder_that_cannot_be_created(tmp_path):
    (tmp_path / "檔案").write_text("")
    store = RecoveryStore(tmp_path / "檔案" / "recovery")
    with pytest.raises(RecoveryError, match="無法寫入"):
        store.write(snapshot_of(MOTOR))
    assert list(store.leftovers()) == []
