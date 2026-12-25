"""複製與貼上的內容與位置：和獨立計算的預期比對，不依賴介面。"""

import json
import random
from pathlib import Path

import numpy as np
import pytest
from test_modelfile import CASES

from labcontrol.apps.clipboard import ClipboardError, avoid, center_at, copy_blocks, read_blocks
from labcontrol.apps.diagram import GAP_X, GAP_Y, GRID, WIDTH, block_height, place_missing
from labcontrol.blocks.library import load_library
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import POSITION_LIMIT, Model, same_value
from labcontrol.core.modelfile import dump_model, load_model, parse_model
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

LIBRARY = load_library()
EXAMPLES = sorted((Path(__file__).parents[1] / "examples").glob("*.lcmodel"))
GAIN, CLOCK, SUM = "labcontrol.math.gain", "labcontrol.sources.clock", "labcontrol.math.sum"
CODE = "labcontrol.custom.python_function"


def example(path):
    model = load_model(path, LIBRARY).model
    place_missing(model)
    return model


def paste(source, chosen, target):
    return target.insert(read_blocks(copy_blocks(source, chosen), target))


def links(model):
    return {(link.source, link.target) for link in model.connections}


def records(model, settings):
    with Simulation(compile_model(model), solver=settings.solver, step=settings.step) as simulation:
        simulation.run(settings.stop_time)
    return simulation.result.records


# --- 內容 ---


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_copies_hold_the_chosen_blocks_and_the_links_between_them(path):
    source, rng = example(path), random.Random(3)
    ids = [node.id for node in source.nodes]
    cut_links = 0
    for size in [1, len(ids), *(rng.randint(1, len(ids)) for _ in range(30))]:
        chosen = rng.sample(ids, size)
        target = example(rng.choice(EXAMPLES))
        before, text = links(target), dump_model(target)
        old = {node.id: node for node in target.nodes}
        names = [node.name for node in target.nodes]
        ids_map = paste(source, chosen, target)
        assert list(ids_map) == [i for i in ids if i in chosen]  # 依模型的順序
        assert not old.keys() & set(ids_map.values())
        for a, b in ids_map.items():
            one, two = source.node(a), target.node(b)
            assert (one.type_id, one.version) == (two.type_id, two.version)
            assert same_value(dict(one.params), dict(two.params))
            assert one.block is not two.block and two.problem is None
            assert source.position(a) == target.position(b)
        inside = set()
        for a, b in links(source):
            if a.block_id in chosen and b.block_id in chosen:
                inside.add(((ids_map[a.block_id], a.port), (ids_map[b.block_id], b.port)))
            else:
                cut_links += 1
        assert links(target) - before == inside and before <= links(target)
        now = [node.name for node in target.nodes]
        assert now[: len(names)] == names and len(set(now)) == len(now)
        for block_id in ids_map.values():  # 原有的部分完全不變
            target.remove(block_id)
        data, was = json.loads(dump_model(target)), json.loads(text)
        assert data.pop("last_id") == was.pop("last_id") + size
        assert data == was
    assert cut_links > 20


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_two_copies_simulate_exactly_like_the_original(path):
    source, settings = example(path), load_model(path, LIBRARY).settings
    expected = records(source, settings)
    target = Model(LIBRARY)
    for _ in range(2):
        paste(source, [node.id for node in source.nodes], target)
    assert expected
    found = records(target, settings)
    assert len(found) == 2 * len(expected)
    for number, record in enumerate(found):
        wanted = expected[number % len(expected)]
        assert np.array_equal(record.time, wanted.time)
        for one, two in zip(record.series, wanted.series, strict=True):
            assert np.array_equal(one.values, two.values)


@pytest.mark.parametrize("type_id, params", CASES)
def test_every_parameter_is_copied(type_id, params):
    model = Model(LIBRARY)
    block_id = model.add(f"labcontrol.{type_id}", params=params)
    (copied,) = paste(model, [block_id], model).values()
    one, two = model.node(block_id), model.node(copied)
    assert same_value(dict(one.params), dict(two.params))
    assert one.block.params.keys() == two.block.params.keys()
    for name, value in one.block.params.items():
        assert np.array_equal(value, two.block.params[name])  # 換算後的值也完全相同


def test_names_continue_the_numbering():
    model = Model(LIBRARY)
    for name in ("增益", "增益 2", "感測器 9", "第 0", "A 2 3", "全新"):
        model.add(GAIN, name)
    ids = [node.id for node in model.nodes]
    model.rename(ids[-1], "改過")
    source = Model(LIBRARY)
    for name in ("增益", "增益 2", "感測器 9", "第 0", "A 2 3", "全新"):
        source.add(GAIN, name)
    added = paste(source, [node.id for node in source.nodes], model).values()
    names = [model.node(i).name for i in added]
    assert names == ["增益 3", "增益 4", "感測器 10", "第 0 2", "A 2 4", "全新"]


def test_copies_are_independent_and_identifiers_are_not_reused():
    model = Model(LIBRARY)
    a = model.add(GAIN, params={"gain": [1.0, 2.0]})
    before = model.state()
    (b,) = paste(model, [a], model).values()
    model.set_params(b, {"gain": 5})
    model.rename(b, "另一個")
    assert model.node(a).params["gain"] == [1.0, 2.0] and model.node(a).name == "增益"
    model.reset(before)
    (c,) = paste(model, [a], model).values()
    assert (a, b, c) == ("b1", "b2", "b3")
    assert model.add(GAIN) == "b4"
    assert parse_model(dump_model(model), LIBRARY).model.last_id == 4


def test_unusable_blocks_and_broken_links_are_kept():
    model = Model(LIBRARY)
    clock, total = model.add(CLOCK), model.add(SUM, params={"signs": "+++"})
    model.connect((clock, "y"), (total, "u3"))
    model.set_params(total, {"signs": "++"})  # u3 消失
    data = json.loads(dump_model(model))
    data["blocks"][0] |= {"type": "missing.block", "type_version": 7, "params": {"x": 1.5}}
    source = parse_model(json.dumps(data), LIBRARY).model
    target = Model(LIBRARY)
    target.add(CLOCK, source.node(clock).name)
    ids = paste(source, [clock, total], target)
    node = target.node(ids[clock])
    assert (node.type_id, node.version, dict(node.params)) == ("missing.block", 7, {"x": 1.5})
    assert node.problem.block == node.name != source.node(clock).name
    assert links(target) == {((ids[clock], "y"), (ids[total], "u3"))}
    assert not target.check().ok


def test_consent_to_code_is_not_copied():
    model = Model(LIBRARY)
    a = model.add(CODE)
    model.approve_code(model.pending_code)
    paste(model, [a], model)
    assert not model.pending_code  # 已經同意過相同的內容
    other = Model(LIBRARY)
    ids = paste(model, [a], other)
    assert list(other.pending_code) == [ids[a]]


def test_contents_that_cannot_be_pasted_leave_the_model_unchanged():
    model = Model(LIBRARY)
    a = model.add(GAIN)
    text, good = dump_model(model), json.loads(copy_blocks(model, [a]))
    bad = [
        "",
        "文字",
        "{}",
        json.dumps(good | {"format_version": 999}),
        json.dumps(good | {"blocks": good["blocks"] * 2}),
        json.dumps(good | {"connections": [{"from": ["b9", "y"], "to": [a, "u"]}]}),
    ]
    for content in bad:
        with pytest.raises(LabControlError):
            read_blocks(content, model)
    with pytest.raises(ClipboardError, match="沒有模組"):
        read_blocks(json.dumps(good | {"blocks": []}), model)
    assert model.insert(Model(LIBRARY)) == {}
    assert dump_model(model) == text


# --- 位置 ---


def scattered(rng, count):
    model = Model(LIBRARY)
    for _ in range(count):
        block_id = model.add(rng.choice([GAIN, "labcontrol.control.pid", CLOCK]))
        model.place({block_id: (rng.randrange(-30, 30) * GRID, rng.randrange(-40, 40) * GRID)})
    return model


def boxes(model):
    return [(*model.position(n.id), block_height(n.block)) for n in model.nodes]


def test_group_moves_down_to_the_first_place_that_touches_nothing():
    """和逐格往下找的結果比對。"""
    rng, shifted = random.Random(5), 0
    for _ in range(200):
        model, part = scattered(rng, rng.randrange(12)), scattered(rng, rng.randint(1, 5))
        there, group = boxes(model), boxes(part)

        def clear(shift, there=there, group=group):
            return all(
                abs(x - a) >= WIDTH + GAP_X
                or b >= y + shift + h + GAP_Y
                or b + k + GAP_Y <= y + shift
                for x, y, h in group
                for a, b, k in there
            )

        wanted = next(s for s in range(0, 100_000, GRID) if clear(s))
        avoid(part, model)
        assert boxes(part) == [(x, y + wanted, h) for x, y, h in group]
        shifted += wanted > 0
    assert shifted > 50


def test_blocks_without_a_position_are_arranged():
    model = Model(LIBRARY)  # 以 Python 建立的模型沒有位置
    a, b = model.add(CLOCK), model.add(GAIN)
    model.connect((a, "y"), (b, "u"))
    part = read_blocks(copy_blocks(model, [a, b]), model)
    assert part.position(b).x == part.position(a).x + WIDTH + GAP_X
    assert model.position(a) is None


def test_group_is_centered_on_the_grid_and_stays_inside_the_limit():
    model = Model(LIBRARY)
    a, b = model.add(GAIN), model.add(GAIN)
    model.place({a: (1000, 500), b: (1200, 640)})  # 方塊的大小是 100 × 60
    center_at(model, 3, -4)
    assert (model.position(a), model.position(b)) == ((-150, -100), (50, 40))
    center_at(model, 1e12, -1e12)
    assert model.position(b) == (POSITION_LIMIT, 140 - POSITION_LIMIT)
    assert model.position(a) == (POSITION_LIMIT - 200, -POSITION_LIMIT)
    # 下方沒有空間時留在原處，不超出範圍。
    bottom = Model(LIBRARY)
    bottom.place({bottom.add(GAIN): (0, POSITION_LIMIT)})
    part = read_blocks(dump_model(bottom), bottom)
    avoid(part, bottom)
    assert boxes(part) == boxes(bottom)
