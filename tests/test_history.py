"""模型的復原與重做：和當時存檔的文字比對，不依賴介面。"""

import random
from pathlib import Path

import pytest

from labcontrol.apps.history import LIMIT, ModelHistory
from labcontrol.blocks.library import load_library
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import Model
from labcontrol.core.modelfile import dump_model, load_model, parse_model

LIBRARY = load_library()
EXAMPLES = sorted((Path(__file__).parents[1] / "examples").glob("*.lcmodel"))
GAIN, CLOCK, SCOPE = "labcontrol.math.gain", "labcontrol.sources.clock", "labcontrol.output.scope"
SUM, CODE = "labcontrol.math.sum", "labcontrol.custom.python_function"


def edit(model, rng):
    """隨機做一次編輯；不能進行的編輯會丟出錯誤而模型不變。"""
    ids = [node.id for node in model.nodes]
    kind = rng.choice(["add", "remove", "place", "clear", "rename", "params", "connect", "cut"])
    if kind == "add" or not ids:
        model.add(rng.choice([GAIN, CLOCK, SCOPE, SUM]))
    elif kind == "remove":
        model.remove(rng.choice(ids))
    elif kind == "place":
        chosen = rng.sample(ids, min(3, len(ids)))
        model.place({i: (rng.randint(-99, 99), rng.randint(-99, 99)) for i in chosen})
    elif kind == "clear":
        model.place({rng.choice(ids): None})
    elif kind == "rename":
        model.rename(rng.choice(ids), f"名稱 {rng.randint(0, 9)}")
    elif kind == "params":
        gains = [n.id for n in model.nodes if n.type_id == GAIN]
        if gains:
            model.set_params(rng.choice(gains), {"gain": rng.randint(-9, 9)})
    elif kind == "connect":
        outputs = [(n.id, p.name) for n in model.nodes for p in n.block.output_ports]
        inputs = [(n.id, p.name) for n in model.nodes for p in n.block.input_ports]
        if outputs and inputs:
            model.connect(rng.choice(outputs), rng.choice(inputs))
    elif model.connections:
        model.disconnect(rng.choice(model.connections).target)


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
@pytest.mark.parametrize("seed", range(5))
def test_random_edits_undo_to_the_original_text_and_redo_again(path, seed):
    model, rng = load_model(path, LIBRARY).model, random.Random(seed)
    history, texts = ModelHistory(model), [dump_model(model)]
    while len(texts) <= 80:
        try:
            edit(model, rng)
        except LabControlError:
            pass
        text = dump_model(model)
        if history.record("編輯"):
            texts.append(text)
        else:
            assert text == texts[-1]
    for text in reversed(texts[:-1]):
        assert history.go(-1)
        assert dump_model(model) == text
    assert history.undo_label is None and not history.go(-1)
    for text in texts[1:]:
        assert history.go(1)
        assert dump_model(model) == text
    assert history.redo_label is None and not history.go(1)


def test_random_walk_and_new_branches_match_the_texts_of_the_time():
    model, rng = Model(LIBRARY), random.Random(3)
    history, texts, now = ModelHistory(model), [dump_model(model)], 0
    for _ in range(600):
        offset = rng.choice([-1, -1, 1, 0, 0])
        if offset:
            possible = 0 <= now + offset < len(texts)
            assert history.go(offset) is possible
            now += offset * possible
        else:
            try:
                edit(model, rng)
            except LabControlError:
                pass
            if history.record("編輯"):  # 復原後再編輯，原本可以重做的步驟就不再有效
                texts = [*texts[: now + 1], dump_model(model)]
                now += 1
        assert dump_model(model) == texts[now]
        assert (history.undo_label is not None, history.redo_label is not None) == (
            now > 0,
            now < len(texts) - 1,
        )


def test_oldest_steps_are_dropped():
    model = Model(LIBRARY)
    block, history = model.add(GAIN), ModelHistory(model)
    for x in range(LIMIT + 5):
        model.place({block: (x, 0)})
        history.record("移動")
    count = 0
    while history.go(-1):
        count += 1
    assert count == LIMIT
    assert model.position(block) == (4, 0)  # 最初的位置與前 4 步已捨棄


def test_identifiers_are_never_reused_after_undo():
    model = Model(LIBRARY)
    history = ModelHistory(model)
    first = model.add(GAIN)
    history.record("加入")
    history.go(-1)
    assert model.last_id == 0
    second = model.add(GAIN)
    assert (first, second, model.last_id) == ("b1", "b2", 2)
    model.remove(second)
    again = parse_model(dump_model(model), LIBRARY).model
    assert again.last_id == 2 and again.add(GAIN) == "b3"


def test_labels_and_what_a_step_changes():
    model = Model(LIBRARY)
    history = ModelHistory(model)
    assert (history.undo_label, history.redo_label) == (None, None)
    assert not history.rewires(-1) and not history.rewires(1)
    block = model.add(GAIN)
    history.record("加入")
    model.place({block: (10, 0)})
    history.record("移動")
    assert not history.record("沒有改變")
    assert history.undo_label == "移動" and not history.rewires(-1)
    history.go(-1)
    assert (history.undo_label, history.redo_label) == ("加入", "移動")
    assert history.rewires(-1) and not history.rewires(1)


def test_repeated_moves_become_one_step():
    model = Model(LIBRARY)
    block = model.add(GAIN)
    model.place({block: (0, 0)})
    history = ModelHistory(model)

    def shift(x, merge, label="移動"):
        model.place({block: (x, 0)})
        history.record(label, merge=merge)

    shift(10, False)
    shift(20, True)
    shift(30, True)
    history.go(-1)
    assert model.position(block) == (0, 0)
    history.go(1)
    assert model.position(block) == (30, 0)
    shift(40, True)  # 剛重做完，不可併入先前的步驟
    shift(50, True, "另一種操作")
    for x in (40, 30, 0):
        history.go(-1)
        assert model.position(block) == (x, 0)
    shift(10, True)  # 最早的內容不可被取代
    history.go(-1)
    assert model.position(block) == (0, 0)


def test_unavailable_blocks_come_back_with_their_name():
    text = dump_model(load_model(EXAMPLES[0], LIBRARY).model)
    model = parse_model(text.replace('"labcontrol.output.scope"', '"missing.scope"'), LIBRARY).model
    broken = next(node for node in model.nodes if node.problem is not None)
    before, history, name = dump_model(model), ModelHistory(model), broken.name
    model.rename(broken.id, "改名")
    history.record("改名")
    model.remove(broken.id)
    history.record("刪除")
    history.go(-1)
    assert model.node(broken.id).problem.block == "改名"
    history.go(-1)
    assert model.node(broken.id).problem.block == name
    assert dump_model(model) == before


def test_approval_of_custom_code_is_kept_but_not_granted():
    model = Model(LIBRARY)
    block = model.add(CODE)
    history = ModelHistory(model)
    model.remove(block)
    history.record("刪除")
    history.go(-1)
    assert list(model.pending_code) == [block]  # 復原不代替使用者同意
    model.approve_code(model.pending_code)
    history.go(1)
    history.go(-1)
    assert not model.pending_code
