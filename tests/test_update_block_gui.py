"""把重新設計的結果填入方塊圖中已有的模組：哪些參數改變、哪些保留，以及不能更新時的說明。

完整的設計流程（含模擬與手算的比對）在 ``test_design_examples.py``。
"""

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from test_from_blank import window  # noqa: F401
from test_root_locus_gui import fill
from test_spectrum_gui import click, settled
from test_system_gui import pick
from test_table_gui import during

from labcontrol.analysis.estimation import kalman
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.statefeedback import place_poles
from labcontrol.analysis.systems import state_space, transfer_function
from labcontrol.analysis.tuning import ControllerKind
from labcontrol.apps.redesign import Target, targets, updated
from labcontrol.apps.state_feedback_tool import Command, FeedbackSettings
from labcontrol.apps.state_feedback_tool import analyse as regulate
from labcontrol.apps.tuning_tool import Goal, TuningSettings
from labcontrol.apps.tuning_tool import analyse as tune
from labcontrol.blocks.control import estimator_params, feedback_params
from labcontrol.blocks.library import load_library
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings, dump_model, parse_model, save_model
from labcontrol.core.units import Quantity
from labcontrol.gui.filter_dialog import FilterDialog
from labcontrol.gui.placing_dialog import ExistingBlocks
from labcontrol.gui.tuning_dialog import TuningDialog

PID = "labcontrol.control.pid"
FEEDBACK = "labcontrol.control.state_feedback"
ESTIMATOR = "labcontrol.control.state_estimator"
LAG = NamedSystem("馬達", transfer_function([3], [1, 2]))
MASS = NamedSystem("滑車", state_space([[0, 1], [0, 0]], [[0], [1]], [[1, 0]]))
LIMITS = {"limit": "both", "lower": -5.0, "upper": 5.0}
SETTINGS = TuningSettings(ControllerKind.PI, Goal.CROSSOVER, 4.0, 60.0)


REGISTRY = load_library()


def model_with(*blocks):
    model = Model(REGISTRY)
    return model, [model.add(*block) for block in blocks]


def apply(model, block_id, design):
    """和主視窗相同的更新；傳回計算用的參數與說明。"""
    update = updated(model.node(block_id), design)
    model.configure(block_id, model.node(block_id).name, update.params)
    return model.node(block_id).block.params, "\n".join(update.notes)


# --- 參數 ---


def test_pid_keeps_everything_the_design_does_not_decide():
    kept = {**LIMITS, "anti_windup": "back_calculation", "derivative_on": "measurement"}
    given = {**kept, "kp": 1, "ki": 2, "kd": 0.5, "timing": "discrete", "period": Quantity(5, "ms")}
    model, (block,) = model_with((PID, "控制", given))
    kind, design = tune(LAG, SETTINGS).block
    assert kind == PID and "timing" not in design  # 連續的設計沒有列出執行方式
    params, notes = apply(model, block, design)
    assert params["timing"] == "continuous" and "執行方式：離散 → 連續" in notes
    assert (params["kp"], params["ki"], params["kd"]) == (design["kp"], design["ki"], 0)
    assert {name: params[name] for name in kept} == kept
    assert model.node(block).params["period"] == Quantity(5, "ms")
    assert "上下限沒有改變" in notes and "初始值" not in notes


def test_equal_values_keep_their_units_and_are_not_a_change():
    design = {"kp": 2.0, "ki": 0.5, "kd": 0.0, "timing": "discrete", "period": 0.001}
    given = {"kp": 2, "ki": 0.5, "timing": "discrete", "period": Quantity(1, "ms")}
    model, (block,) = model_with((PID, "控制", given))
    before = model.node(block).params
    _, notes = apply(model, block, design)
    assert model.node(block).params is before  # 沒有列出的 kd 也不列出
    assert "沒有改變" in notes and "沒有設定輸出的上下限" in notes


def test_feedback_can_switch_between_gain_and_integral():
    given = {"gain": [[1, 2]], "reference_gain": 9.0, **LIMITS, "initial_integral": 0.5}
    given |= {"timing": "discrete", "period": 0.02}
    model, (block,) = model_with((FEEDBACK, "回授", given))
    integral = place_poles(MASS.system, [-1, -2, -3], integral=True)
    params, notes = apply(model, block, feedback_params(integral))
    assert (params["command"], params["timing"]) == ("integral", "continuous")
    np.testing.assert_allclose(params["gain"], [[11, 6]])  # (s+1)(s+2)(s+3)
    np.testing.assert_allclose(params["integral_gain"], [[6]])
    assert "「誤差積分的初始值」仍是 0.5" in notes

    params, _ = apply(model, block, feedback_params(place_poles(MASS.system, [-1, -2])))
    assert params["command"] == "gain"
    np.testing.assert_allclose(params["gain"], [[2, 3]])
    np.testing.assert_allclose(params["reference_gain"], [[2]])
    assert (params["limit"], float(params["lower"]), float(params["upper"])) == ("both", -5, 5)


def test_design_without_a_command_clears_the_old_one():
    """留下舊的倍率時，命令會以錯誤的大小影響輸出。"""
    model, (block,) = model_with((FEEDBACK, "回授", {"gain": [[1, 2]], "reference_gain": 9.0}))
    both = NamedSystem("滑車", state_space(MASS.system.a, MASS.system.b, np.eye(2)))
    _, design = regulate(both, FeedbackSettings()).block  # 輸出比輸入多，不跟隨命令
    assert "reference_gain" not in design
    params, notes = apply(model, block, design)
    assert float(params["reference_gain"]) == 0 and "命令的倍率：9 → 0" in notes


def test_estimator_keeps_the_initial_state():
    given = {"a": [[-1]], "b": [[1]], "c": [[1]], "d": 0, "gain": 0.5, "initial_state": 0.2}
    model, (block,) = model_with((ESTIMATOR, "估計", given))
    design = kalman(MASS.system, 1.0, 1.0)
    params, notes = apply(model, block, estimator_params(design))
    np.testing.assert_allclose(params["gain"], [[3**0.5], [1]], rtol=1e-9)  # 黎卡提方程式的解析解
    np.testing.assert_array_equal(params["a"], MASS.system.a)
    assert float(params["initial_state"]) == 0.2 and "「初始狀態」仍是 0.2" in notes


def test_only_usable_blocks_of_the_same_kind_are_listed():
    inner, (deep,) = model_with((PID, "內層", {}))
    model, (_, first, broken) = model_with(
        (FEEDBACK, "回授", {}), (PID, "外層", {}), (PID, "壞掉", {"tracking_time": 7})
    )
    system = model.add_subsystem(inner, "控制箱")
    text = dump_model(model, SimulationSettings())
    assert text.count('"tracking_time": 7') == 1
    model = parse_model(text.replace('"tracking_time": 7', '"tracking_time": -7'), REGISTRY).model
    assert model.node(broken).problem is not None  # 參數不合規定，須先在方塊圖修正
    found = targets(model, PID)
    assert [t.path for t in found] == [first, f"{system}/{deep}"]
    assert "控制箱" in found[-1].name and "內層" in found[-1].name


# --- 主視窗與對話框 ---


def opened(window, tmp_path, model, stop_time=0.1):  # noqa: F811
    path = tmp_path / "模型.lcmodel"
    save_model(path, model, SimulationSettings(stop_time=stop_time, step=0.01))
    assert window.open_file(path)
    window.show_workspace()
    space = window._workspace
    space.add_variables((LAG, MASS))
    space.select({"馬達"})
    return space


def design_pi(qtbot, dialog):
    pick(qtbot, dialog, dialog.kind, "PI")
    pick(qtbot, dialog, dialog.goal, "交越頻率")
    fill(qtbot, dialog, dialog.frequency, "4")


def closed_loop(**params):
    model, (command, pid, plant, scope) = model_with(
        ("labcontrol.sources.constant", "命令", {"value": 1.0}),
        (PID, "控制", params),
        ("labcontrol.continuous.transfer_function", "馬達",
         {"numerator": [3], "denominator": [1, 2]}),
        ("labcontrol.output.scope", "示波器", {"inputs": 1}),
    )  # fmt: skip
    model.connect((command, "y"), (pid, "setpoint"))
    model.connect((plant, "y"), (pid, "measurement"))
    model.connect((pid, "y"), (plant, "u"))
    model.connect((plant, "y"), (scope, "u1"))
    return model, pid


def test_user_chooses_among_several_and_can_undo(qtbot, window, tmp_path):  # noqa: F811
    """不只一個模組時不自動選擇；子系統內的模組也可以更新。"""
    inner, (deep,) = model_with((PID, "內層", LIMITS))
    model, _ = model_with((PID, "外層", {}))
    system = model.add_subsystem(inner, "控制箱")
    space = opened(window, tmp_path, model)
    before = window._model_text()

    def act(dialog):
        design_pi(qtbot, dialog)
        assert dialog.place_button.isEnabled() and not dialog.update_button.isEnabled()
        assert dialog.target.count() == 2 and dialog.target.currentIndex() == -1
        dialog.target.setCurrentIndex(1)
        click(qtbot, dialog.update_button)
        text = dialog.message.text()
        assert "內層" in text and "比例增益：1 → " in text
        assert "更新後模型有錯誤" not in text  # 沒有連接的輸入是原本就有的問題
        fill(qtbot, dialog, dialog.frequency, "abc")  # 沒有結果時不能更新
        for index in (0, 1):
            dialog.target.setCurrentIndex(index)
            assert not dialog.update_button.isEnabled()
        fill(qtbot, dialog, dialog.frequency, "4")
        assert dialog.update_button.isEnabled()  # 選擇仍保留
        click(qtbot, dialog.place_button)  # 加入後重新列出，仍是原本選擇的模組
        assert dialog.target.count() == 3 and "內層" in dialog.target.currentText()
        dialog.reject()

    during(qtbot, space.tuning_action, act)
    root = window._opened.model
    _, design = tune(LAG, SETTINGS).block
    params = root.find(f"{system}/{deep}").block.params
    assert (params["kp"], params["ki"], params["upper"]) == (design["kp"], design["ki"], 5)
    assert root.nodes[0].block.params["kp"] == 1  # 沒有選擇的模組不變
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)
    for _ in range(2):
        qtbot.keyClick(window.diagram.canvas, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert window._model_text() == before


def test_panel_adjustment_gives_way_to_the_design(qtbot, window, tmp_path):  # noqa: F811
    """模型的值和設計的結果相同、只有面板調整過時，也須改用設計的值；其他調整保留。"""
    _, design = tune(LAG, SETTINGS).block
    model, pid = closed_loop(**design, **LIMITS)
    space = opened(window, tmp_path, model)
    window._execution.tune(pid, {"kp": 50.0, "upper": 4.0})
    window.panel._show_adjusted()
    before = window._model_text()

    def act(dialog):
        design_pi(qtbot, dialog)
        assert dialog.target.currentText() == "控制"  # 只有一個，已經選取
        click(qtbot, dialog.update_button)
        text = dialog.message.text()
        assert "沒有改變" in text and "不再使用操作面板對「比例增益」的調整" in text
        dialog.reject()

    during(qtbot, space.tuning_action, act)
    assert window._model_text() == before
    used = window._execution.params(pid)
    assert (used["kp"], used["upper"]) == (design["kp"], 4)
    assert [(i.spec.name, i.current) for i in window.panel.adjusted] == [("upper", 4)]
    assert "比例增益" in window.messages.text


def test_changed_design_also_drops_the_unchanged_part(qtbot, window, tmp_path):  # noqa: F811
    """ki 改變而 kp 和模型相同時，調整過的 kp 不可和新的 ki 一起使用。"""
    _, design = tune(LAG, SETTINGS).block
    model, pid = closed_loop(kp=design["kp"], ki=0.1)
    space = opened(window, tmp_path, model)
    window._execution.tune(pid, {"kp": 50.0})
    window.panel._show_adjusted()

    def act(dialog):
        design_pi(qtbot, dialog)
        click(qtbot, dialog.update_button)
        dialog.reject()

    during(qtbot, space.tuning_action, act)
    used = window._execution.params(pid)
    assert (used["kp"], used["ki"]) == (design["kp"], design["ki"])
    assert not window.panel.adjusted


def test_incompatible_block_is_left_alone(window, tmp_path):  # noqa: F811
    """兩個輸出的上下限不能用於一個輸出的設計：說明原因，模型與目前的一層都不變。"""
    given = {"gain": [[1, 2], [3, 4]], "limit": "both", "lower": [-1, -2], "upper": [1, 2]}
    inner, (deep,) = model_with((FEEDBACK, "回授", given))
    model, _ = model_with()
    system = model.add_subsystem(inner, "控制箱")
    opened(window, tmp_path, model)
    before = window._model_text()
    _, design = regulate(MASS, FeedbackSettings(command=Command.GAIN)).block
    with pytest.raises(LabControlError, match="限"):
        window._update_block(f"{system}/{deep}", FEEDBACK, design)
    assert window._model_text() == before and window.diagram.canvas.diagram.path == ()
    assert window._designed == ("", frozenset())


def test_running_model_is_not_changed(qtbot, window, tmp_path):  # noqa: F811
    model, pid = closed_loop()
    space = opened(window, tmp_path, model, stop_time=1000.0)
    before = window._model_text()
    window.run_model()
    _, design = tune(LAG, SETTINGS).block

    def act(dialog):
        design_pi(qtbot, dialog)
        click(qtbot, dialog.update_button)
        assert "執行中不能修改模組" in dialog.message.text() and window._active
        window.stop_model()
        qtbot.waitUntil(lambda: window.diagram.canvas.editable)  # 比執行結束晚一次更新
        assert window._model_text() == before
        click(qtbot, dialog.update_button)  # 停止後不必重新設計
        assert "已更新" in dialog.message.text()
        dialog.reject()

    during(qtbot, space.tuning_action, act)
    assert window._opened.model.node(pid).block.params["kp"] == design["kp"]


def test_missing_blocks_are_explained(qtbot, window):  # noqa: F811
    nothing = ExistingBlocks(lambda _: (), lambda *_: pytest.fail("不應更新"))
    dialog = TuningDialog((LAG,), existing=nothing)
    qtbot.addWidget(dialog)
    dialog.show()
    settled(qtbot, dialog)
    design_pi(qtbot, dialog)
    assert "沒有可以更新的「PID」模組" in dialog.target.placeholderText()
    assert not dialog.target.isEnabled() and not dialog.update_button.isEnabled()
    assert window._blocks_to_update(PID) == ()  # 還沒有開啟模型


def test_row_is_only_shown_where_it_can_be_used(qtbot):
    from test_filter_gui import RAW

    some = ExistingBlocks(lambda _: (Target("b1", "x"),), lambda *_: "")
    for dialog, expected in (
        (TuningDialog((LAG,)), False),
        (TuningDialog((LAG,), existing=some), True),
        (FilterDialog((RAW,)), False),
    ):
        qtbot.addWidget(dialog)
        dialog.show()
        settled(qtbot, dialog)
        assert dialog.update_row.isVisible() is expected
