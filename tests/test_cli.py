import os
import subprocess
import sys

import pytest

from labcontrol import __version__, cli


def test_info_lists_required_packages(capsys):
    assert cli.main(["info"]) == 0
    output = capsys.readouterr().out
    assert __version__ in output
    for name in cli.REQUIRED_PACKAGES:
        assert name in output


def test_info_fails_when_required_package_is_missing(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_package_version", lambda name: None if name == "scipy" else "1")
    assert cli.main(["info"]) == 1
    assert "scipy: 未安裝" in capsys.readouterr().out


def test_info_without_optional_video_package(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_package_version", lambda name: None if name == "av" else "1")
    assert cli.main(["info"]) == 0
    assert "[影片] av: 未安裝" in capsys.readouterr().out


def test_gui_without_pyside_explains_how_to_install(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_package_version", lambda name: None)
    assert cli.main(["gui"]) == 2
    message = capsys.readouterr().err
    assert "PySide6" in message
    assert "pip install" in message


def test_unknown_command_is_rejected():
    with pytest.raises(SystemExit) as caught:
        cli.main(["不存在"])
    assert caught.value.code == 2


def test_module_entry_point():
    result = subprocess.run(
        [sys.executable, "-m", "labcontrol", "--version"], capture_output=True, text=True, check=True
    )
    assert __version__ in result.stdout


@pytest.mark.parametrize("arguments", [["info"], ["--help"]])
def test_output_survives_encoding_without_chinese(arguments):
    # 英文版 Windows 將輸出導向檔案時，預設編碼是 cp1252。
    result = subprocess.run(
        [sys.executable, "-m", "labcontrol", *arguments],
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "cp1252"},
    )
    assert result.returncode == 0, result.stderr
    assert b"LabControl" in result.stdout


def test_broken_gui_package_is_explained(monkeypatch, capsys):
    def fail(name):
        raise ImportError("libEGL.so.1: cannot open shared object file")

    monkeypatch.setattr(cli, "_package_version", lambda name: "1")
    monkeypatch.setattr(cli.importlib, "import_module", fail)
    assert cli.main(["gui"]) == 2
    message = capsys.readouterr().err
    assert "libEGL.so.1" in message
    assert "修正方式" in message
