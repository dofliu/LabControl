"""和模型不同的參數：列出、還原，且不把捨入誤差當成調整。"""

import numpy as np
import pytest
from test_binding import Plant

from labcontrol.apps.adjustments import adjustments, restore
from labcontrol.apps.binding import ParamBinding, ValueKind, link_param
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.spec import ParameterError
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.execution import Execution
from labcontrol.engine.simulation import Simulation


def build(registry, type_id, params=None):
    model = Model(registry)
    model.add(type_id, "模組", params)
    return model, Execution(Simulation(compile_model(model), "0.1"), speed=None)


@pytest.fixture
def plant():
    registry = BlockRegistry()
    registry.register([Plant])
    # 模型以 rpm 輸入，比較時須使用換算後的值。
    return build(registry, "test.plant", {"speed": Quantity(100.0, "rpm")})


def test_every_kind_of_change_is_listed_and_restored(plant):
    model, execution = plant
    assert adjustments(execution, model) == ()
    before = execution.params("b1")
    matrix = np.array(before["matrix"])
    matrix[1, 2] = 9.0
    changes = {"count": 3, "enabled": True, "mode": "b", "matrix": matrix, "speed": 0.0}
    execution.tune("b1", changes)
    found = adjustments(execution, model)
    assert {item.spec.name for item in found} == set(changes)
    speed = next(item for item in found if item.spec.name == "speed")
    assert (speed.block_id, speed.block_name, speed.current) == ("b1", "模組", 0.0)
    assert speed.original == pytest.approx(10.471975511965978)  # 100 rpm

    restore(execution, [speed])
    assert {item.spec.name for item in adjustments(execution, model)} == set(changes) - {"speed"}
    restore(execution, adjustments(execution, model))
    assert adjustments(execution, model) == ()
    after = execution.params("b1")
    for name, value in before.items():
        np.testing.assert_array_equal(after[name], value)


def test_a_different_array_size_is_a_change(plant):
    model, execution = plant
    execution.tune("b1", {"matrix": [1.0, 2.0]})
    assert [item.spec.name for item in adjustments(execution, model)] == ["matrix"]


def test_rounding_from_unit_conversion_is_not_a_change():
    inexact = 0
    for value in range(290, 310):
        params = {"value": value / 7}
        model, execution = build(load_library(), "labcontrol.sources.constant", params)
        link = link_param(execution, ParamBinding("b1", "value", "degree"), ValueKind.NUMBER)
        link.write(link.read())
        inexact += execution.params("b1")["value"] != value / 7
        assert adjustments(execution, model) == ()
        link.write(link.read() * (1 + 1e-6))
        assert len(adjustments(execution, model)) == 1
    assert inexact  # 確實有捨入誤差，這項測試才有意義


def test_a_small_value_is_different_from_zero():
    model, execution = build(load_library(), "labcontrol.sources.constant", {"value": 0.0})
    execution.tune("b1", {"value": 1e-12})
    assert len(adjustments(execution, model)) == 1


def test_limits_that_depend_on_each_other_are_restored_together():
    model = Model(load_library())
    source = model.add("labcontrol.sources.constant", "輸入")
    zone = model.add("labcontrol.nonlinear.dead_zone", "死區")
    model.connect((source, "y"), (zone, "u"))
    execution = Execution(Simulation(compile_model(model), "0.1"), speed=None)
    execution.tune(zone, {"lower": 5.0, "upper": 6.0})
    lower, upper = adjustments(execution, model)
    # 只還原上限會低於目前的下限，須說明原因且不改變任何參數。
    with pytest.raises(ParameterError):
        restore(execution, [upper])
    assert execution.params(zone)["upper"] == 6.0
    restore(execution, [lower, upper])
    assert adjustments(execution, model) == ()
