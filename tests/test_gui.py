import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from labcontrol import __version__, cli
from labcontrol.gui.main_window import MainWindow


def test_window_opens_and_quit_action_closes_it(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)
    assert __version__ in window.windowTitle()
    window.quit_action.trigger()
    assert not window.isVisible()


def test_about_dialog_shows_version(qtbot, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "about", lambda parent, title, text: shown.append(text))
    window = MainWindow()
    qtbot.addWidget(window)
    window.about_action.trigger()
    assert __version__ in shown[0]


def test_gui_command_runs_event_loop_until_window_closes(qtbot):
    def close():
        for widget in QApplication.topLevelWidgets():
            if isinstance(widget, MainWindow):
                widget.close()

    QTimer.singleShot(200, close)
    assert cli.main(["gui"]) == 0
