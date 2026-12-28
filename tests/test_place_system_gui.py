"""把工作區的線性系統加入方塊圖：以滑鼠操作後執行模擬，和步階響應的解析解比對。"""

import math

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QToolBar
from test_from_blank import hand, recorded, window  # noqa: F401
from test_main_window import errors  # noqa: F401
from test_model_files import choose  # noqa: F401
from test_spectrum_gui import click

from labcontrol.analysis.discretization import Method, discretize
from labcontrol.analysis.interconnection import series
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import state_space, transfer_function, zero_pole_gain
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.system_tool import block_of
from labcontrol.apps.workbench import SettingsError
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

CTRL = Qt.KeyboardModifier.ControlModifier
SHIFT = Qt.KeyboardModifier.ShiftModifier
LAG = NamedSystem("馬達", transfer_function([3], [1, 2]))  # 3 / (s + 2)
ROOTS = NamedSystem("控制器", zero_pole_gain([-1], [-2, -5], 4))
TWO = NamedSystem(
    "T", state_space([[-1, 0], [0, -5]], np.eye(2), [[1, 0], [2, 3]], [[0, 0], [0, 0.5]])
)
STATIC = NamedSystem("K", transfer_function([3], [2]))
MATRIX = NamedSystem("M", series([[1, 2], [3, 4]]))
WAVE = Variable("x", [1.0, 2.0])


@pytest.fixture
def space(window, errors):  # noqa: F811
    window.new_model()
    window.show_workspace()
    space = window._workspace
    space.shown = errors
    return space


def press(qtbot, space):
    """按下工具列的按鈕。"""
    bar = next(b for b in space.findChildren(QToolBar) if b.windowTitle() == "控制")
    click(qtbot, bar.widgetForAction(space.place_action))


def nodes(window):  # noqa: F811
    return {node.name: node for node in window.diagram.canvas.diagram.model.nodes}


def text_of(window):  # noqa: F811
    return window._model_text()


def simulate(item, stop=2.0, inputs=1, step="0.01"):
    """單位步階輸入時的時刻與輸出；多個輸入時分別是 1、2……倍。"""
    model = Model(load_library())
    kind, params = block_of(item)
    size = [float(i + 1) for i in range(inputs)] if inputs > 1 else 1.0
    source = model.add("labcontrol.sources.constant", None, {"value": size})
    system = model.add(kind, None, params)
    scope = model.add("labcontrol.output.scope", "示波器")
    model.connect((source, "y"), (system, "u"))
    model.connect((system, "y"), (scope, "u1"))
    with Simulation(compile_model(model), step) as simulation:
        simulation.run(stop)
        record = simulation.result["示波器"]
    return record.time, record.series[0].values


# --- 完整的流程 ---


def test_continuous_and_discrete_systems_are_placed_and_simulated(
    qtbot,
    window,  # noqa: F811
    hand,  # noqa: F811
    errors,  # noqa: F811
    choose,  # noqa: F811
    tmp_path,
):
    hand.build(
        [
            ("步階", "命令", 0, 0, {"final_value": "2", "step_time": ("0.5", "s")}),
            ("示波器", "示波器", 4, 0, {"inputs": "2"}),
            ("常數", "多餘", 4, 3, {}),  # 讓放大的範圍足夠
        ],
        "",
    )
    hand.simulation(stop_time="3", step="0.01")
    before = text_of(window)
    window.show_workspace()
    space = window._workspace
    sampled = discretize(LAG.system, 0.1, Method.HOLD).system
    space.add_variables((WAVE, LAG, NamedSystem("馬達_離散", sampled)))
    space.select({"馬達", "馬達_離散"})
    press(qtbot, space)
    assert errors == [] and "加入 2 個模組" in space.statusBar().currentMessage()
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow)

    found = nodes(window)
    assert found["馬達"].type_id == "labcontrol.continuous.transfer_function"
    assert found["馬達_離散"].type_id == "labcontrol.discrete.state_space"
    assert found["馬達_離散"].params["period"] == 0.1
    hand.connect("命令>馬達.u")
    hand.connect("命令>馬達_離散.u")
    hand.connect("馬達>示波器.u1")
    hand.connect("馬達_離散>示波器.u2")

    def check(t, values):
        # 3 / (s + 2) 的步階響應；零階保持在取樣時刻和連續系統相同
        exact = 2 * 1.5 * (1 - np.exp(-2 * np.maximum(t - 0.5, 0)))
        assert t[-1] == 3 and exact[-1] > 2.9
        np.testing.assert_allclose(values["馬達"], exact, atol=1e-6)
        held = 2 * 1.5 * (1 - np.exp(-2 * np.maximum(np.floor(t * 10 + 1e-6) / 10 - 0.5, 0)))
        np.testing.assert_allclose(values["馬達_離散"], held, atol=1e-9)

    first = hand.run()
    check(*first)

    path = tmp_path / "加入.lcmodel"
    choose.paths.append(path)
    assert window.save_as()
    params = {name: node.params for name, node in nodes(window).items()}
    window.open_file(path)
    for name, node in nodes(window).items():
        for key, value in node.params.items():
            assert np.array_equal(value, params[name][key]), (name, key)
    t, again = hand.run()
    check(t, again)
    assert all(np.array_equal(again[name], first[1][name]) for name in again)
    assert before != text_of(window)


def test_each_block_can_be_undone_and_redone(qtbot, window, space):  # noqa: F811
    empty = text_of(window)
    space.add_variables((LAG, TWO))
    press(qtbot, space)
    both = text_of(window)
    assert set(nodes(window)) == {"馬達", "T"}
    canvas = window.diagram.canvas
    first, second = (canvas.diagram.model.position(n.id) for n in nodes(window).values())
    assert first != second
    click(qtbot, window.diagram.undo_button)
    assert set(nodes(window)) == {"馬達"}
    click(qtbot, window.diagram.undo_button)
    assert text_of(window) == empty
    click(qtbot, window.diagram.redo_button)
    click(qtbot, window.diagram.redo_button)
    assert text_of(window) == both


def test_same_name_is_numbered(qtbot, window, space):  # noqa: F811
    space.add_variables((WAVE, LAG))
    assert len(space.selected()) == 2  # 一起選取的變數不影響系統
    press(qtbot, space)
    assert "加入「馬達」，須自行連接" in space.statusBar().currentMessage()
    qtbot.keyClick(space, Qt.Key.Key_B, CTRL | SHIFT)
    assert "加入「馬達 2」" in space.statusBar().currentMessage()
    assert set(nodes(window)) == {"馬達", "馬達 2"}
    assert len(space.workspace) == 2 and space.undo_action.isEnabled()  # 工作區不變


# --- 不能加入 ---


def test_only_available_with_a_selected_system(window, space):  # noqa: F811
    assert not space.place_action.isEnabled()
    assert space.place_action in space.table.actions()  # 右鍵選單
    space.add_variables((WAVE, LAG))
    assert space.place_action.isEnabled()  # 變數不影響系統
    space.select({"x"})
    assert not space.place_action.isEnabled()
    space.select(set())
    assert not space.place_action.isEnabled()


def test_reason_is_explained_without_a_model_or_while_running(qtbot, window, errors):  # noqa: F811
    window.show_workspace()
    space = window._workspace
    space.add_variables((LAG,))
    press(qtbot, space)
    assert "還沒有開啟模型" in errors.pop()
    window.new_model()
    window.diagram.canvas.editable = False
    press(qtbot, space)
    assert "執行中不能加入" in errors.pop() and not nodes(window)
    window.diagram.canvas.editable = True


def test_nothing_is_added_when_one_system_has_no_block(qtbot, window, space):  # noqa: F811
    space.add_variables((LAG, MATRIX))
    press(qtbot, space)
    assert not nodes(window)
    (told,) = space.shown
    assert "「M」只有倍率" in told and "2 個輸入、2 個輸出" in told and "增益" in told


# --- 模組和系統相同 ---


@pytest.mark.parametrize("period", [None, 0.05])
@pytest.mark.parametrize("item", [LAG, ROOTS, TWO, STATIC], ids=lambda item: item.name)
def test_block_has_exactly_the_same_matrices(item, period):
    if period is not None and item.system.order:
        item = NamedSystem(item.name, discretize(item.system, period).system)
    elif period is not None:
        item = NamedSystem(item.name, transfer_function([3], [2], period))
    system = item.system
    model = Model(load_library())
    kind, params = block_of(item)
    block = model.node(model.add(kind, None, params)).block
    group = "continuous" if period is None else "discrete"
    form = "state_space" if system.numerator is None else "transfer_function"
    assert kind == f"labcontrol.{group}.{form}"
    assert params.get("period") == period
    for made, wanted in zip(block.matrices, (system.a, system.b, system.c, system.d), strict=True):
        assert made.shape == wanted.shape and np.array_equal(made, wanted)


def test_roots_and_static_gain_against_hand_calculation():
    # 4 (s + 1) / ((s + 2)(s + 5)) = 0.4 / s + (2/3) / (s + 2) - (16/15) / (s + 5)
    t, y = simulate(ROOTS)
    exact = 0.4 + 2 / 3 * np.exp(-2 * t) - 16 / 15 * np.exp(-5 * t)
    np.testing.assert_allclose(y, exact, atol=1e-6)
    assert simulate(STATIC)[1] == pytest.approx(np.full(201, 1.5))


def test_several_inputs_and_outputs_against_hand_calculation():
    t, y = simulate(TWO, inputs=2)
    x1, x2 = 1 - np.exp(-t), 2 / 5 * (1 - np.exp(-5 * t))
    np.testing.assert_allclose(y, np.stack([x1, 2 * x1 + 3 * x2 + 1], axis=1), atol=1e-6)


def test_static_matrices_with_one_path_use_the_gain():
    one = series([[-2.5]])
    assert one.numerator is None
    assert simulate(NamedSystem("K", one))[1] == pytest.approx(np.full(201, -2.5))


def test_static_matrix_is_refused():
    with pytest.raises(SettingsError, match="沒有對應的模組"):
        block_of(MATRIX)


def test_period_from_measured_times_fits_the_simulation_step():
    item = NamedSystem("D", transfer_function([1], [1, -0.5], 0.1 * (1 + 1e-9)))
    assert block_of(item)[1]["period"] == 0.1
    t, y = simulate(item)
    k = np.floor(t * 10 + 1e-6)
    np.testing.assert_allclose(y, 2 * (1 - 0.5**k), atol=1e-12)
    other = NamedSystem("D", transfer_function([1], [1, -0.5], 0.10001))
    assert block_of(other)[1]["period"] == 0.10001  # 真正的週期不可改變


def test_unstable_system_grows_as_calculated():
    t, y = simulate(NamedSystem("U", transfer_function([1], [1, -1])))
    assert y[-1] == pytest.approx(math.exp(2) - 1, rel=1e-6) and t[-1] == 2
