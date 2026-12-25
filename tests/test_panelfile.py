"""面板檔：內容不變、文字固定，損壞或不合規定時有清楚的說明。"""

import json
import os
import random

import numpy as np
import pytest

from labcontrol import __version__
from labcontrol.apps import panelfile
from labcontrol.apps.binding import ParamBinding, SignalBinding, SignalsBinding
from labcontrol.apps.layout import ARRANGEMENTS, Rect, arrange
from labcontrol.apps.panelfile import (
    PanelFile,
    PanelFileError,
    SavedItem,
    bound_names,
    dump_panel,
    load_panel,
    panel_path,
    parse_panel,
    renamed,
    save_panel,
)
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model

EXAMPLE = PanelFile(
    (
        SavedItem(
            "slider",
            {"title": "目標轉速", "minimum": 0.0, "maximum": 0.1 + 0.2, "logarithmic": False},
            ParamBinding("b1", "final_value", "rpm", (2, 1)),
            Rect(10, 10, 200, 170),
        ),
        SavedItem(
            "switch", {}, ParamBinding("b2", "mode", on="auto", off=-1.5), Rect(0, 5, 90, 60)
        ),
        SavedItem(
            "gauge", {"zones": "1 至 2 = 紅\n「高」"}, SignalBinding("b10", "y"), Rect(1, 2, 3, 4)
        ),
        SavedItem(
            "animation",
            {},
            SignalsBinding(
                (("x", SignalBinding("b1", "y", "cm", (2,))), ("角", SignalBinding("b2", "y")))
            ),
            Rect(0, 0, 10, 20),
        ),
    ),
    {"b2": "控制器", "b1": "目標", "b10": "轉速"},
)
# 逐字寫出，排版改變時才會發現。
TEXT = """{
  "format": "labcontrol-panel",
  "format_version": 2,
  "app_version": "@VERSION@",
  "blocks": {
    "b1": "目標",
    "b10": "轉速",
    "b2": "控制器"
  },
  "items": [
    {
      "type": "slider",
      "place": [10, 10, 200, 170],
      "binding": {
        "block": "b1",
        "param": "final_value",
        "unit": "rpm",
        "element": [2, 1]
      },
      "properties": {
        "logarithmic": false,
        "maximum": 0.30000000000000004,
        "minimum": 0.0,
        "title": "目標轉速"
      }
    },
    {
      "type": "switch",
      "place": [0, 5, 90, 60],
      "binding": {
        "block": "b2",
        "param": "mode",
        "on": "auto",
        "off": -1.5
      },
      "properties": {}
    },
    {
      "type": "gauge",
      "place": [1, 2, 3, 4],
      "binding": {
        "block": "b10",
        "port": "y"
      },
      "properties": {
        "zones": "1 至 2 = 紅\\n「高」"
      }
    },
    {
      "type": "animation",
      "place": [0, 0, 10, 20],
      "binding": {
        "signals": {
          "x": {
            "block": "b1",
            "port": "y",
            "unit": "cm",
            "element": [2]
          },
          "角": {
            "block": "b2",
            "port": "y"
          }
        }
      },
      "properties": {}
    }
  ]
}
""".replace("@VERSION@", __version__)


def test_the_text_is_fixed_and_restores_everything(tmp_path):
    assert dump_panel(EXAMPLE) == TEXT
    path = tmp_path / "面板.lcpanel"
    save_panel(path, EXAMPLE)
    assert path.read_bytes() == TEXT.encode()
    assert load_panel(path) == EXAMPLE
    empty = PanelFile((), {})
    assert parse_panel(dump_panel(empty)) == empty


def test_a_byte_order_mark_and_windows_line_ends_are_accepted(tmp_path):
    path = tmp_path / "a.lcpanel"
    path.write_bytes(b"\xef\xbb\xbf" + TEXT.replace("\n", "\r\n").encode())
    assert load_panel(path) == EXAMPLE


def change(*path, value):
    data = json.loads(TEXT)
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return json.dumps(data)


ITEM = ("items", 0)
BINDING = (*ITEM, "binding")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (TEXT[:300], "不是正確的 JSON"),
        (TEXT.replace("labcontrol-panel", "labcontrol-model"), "這不是 LabControl 面板檔"),
        ("[]", "這不是 LabControl 面板檔"),
        (change("format_version", value=3), "只支援到第 2 版"),
        (change("format_version", value=True), "「format_version」不合規定"),
        (change("extra", value=1), "不認識的欄位「extra」"),
        (change("blocks", "b1", value=3), "「blocks」不合規定"),
        (change(*ITEM, value=3), "第 1 個元件的格式不正確"),
        (change(*ITEM, "type", value=3), "第 1 個元件的欄位「type」不合規定"),
        (change(*ITEM, "extra", value=3), "第 1 個元件有不認識的欄位「extra」"),
        (change(*ITEM, "place", value=[1, 2, 3]), "「place」不合規定"),
        (change(*ITEM, "place", value=[-1, 2, 3, 4]), "「place」不合規定"),
        (change(*ITEM, "place", value=[1, 2, 0, 4]), "「place」不合規定"),
        (change(*ITEM, "place", value=[1, 2, 3, 0]), "「place」不合規定"),
        (change(*ITEM, "place", value=[1, 2, 3.0, 4]), "「place」不合規定"),
        (change(*ITEM, "place", value=[True, 2, 3, 4]), "「place」不合規定"),
        (change(*ITEM, "place", value=[10**9, 2, 3, 4]), "「place」不合規定"),
        (change(*ITEM, "properties", "title", value=None), "「title」不合規定"),
        (change("items", 3, "binding", "param", value="a"), "不認識的欄位「param」"),
        (change("items", 3, "binding", "signals", value=[]), "欄位「signals」不合規定"),
        (change("items", 3, "binding", "signals", value={"x": 1}), "訊號 x 的格式不正確"),
        (
            change("items", 3, "binding", "signals", "x", "param", value="a"),
            "不認識的欄位「param」",
        ),
        (change("items", 3, "binding", "signals", "x", "element", value=[0]), "從 1 開始"),
        (change(*BINDING, "param", value=1), "binding 的欄位「param」不合規定"),
        (change(*BINDING, "port", value="y"), "不認識的欄位「param」"),
        (change(*BINDING, "on", value=True), "「on」不合規定"),
        (change(*BINDING, "unit", value=1), "「unit」不合規定"),
        (change(*BINDING, "element", value=[0]), "「element」不合規定"),
        (change(*BINDING, "element", value=[True]), "「element」不合規定"),
        (change(*BINDING, value={"block": "b1"}), "缺少欄位「param」"),
        (change("items", 2, "binding", "on", value=1), "不認識的欄位「on」"),
        (TEXT.replace("0.30000000000000004", "NaN"), "不是有限的數值"),
        (TEXT.replace('"minimum"', '"maximum"'), "欄位「maximum」重複"),
    ],
)
def test_damaged_files_are_explained(text, message):
    with pytest.raises(PanelFileError, match=message) as caught:
        parse_panel(text)
    assert "模型檔" not in str(caught.value)


def test_problems_with_the_file_name_the_file(tmp_path):
    with pytest.raises(PanelFileError, match=r"沒有\.lcpanel"):
        load_panel(tmp_path / "沒有.lcpanel")
    path = tmp_path / "壞.lcpanel"
    path.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(PanelFileError, match=r"「壞\.lcpanel」：檔案不是 UTF-8"):
        load_panel(path)


def test_a_failed_save_keeps_the_original_file(tmp_path, monkeypatch):
    path = tmp_path / "a.lcpanel"
    save_panel(path, EXAMPLE)

    def fail(*_):
        raise PermissionError(13, "Permission denied")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail)
        with pytest.raises(PanelFileError, match="無法寫入"):
            save_panel(path, PanelFile((), {}))
    for value, message in (
        ("\ud800", "無法編碼"),
        (float("nan"), "屬性「title」的值「nan」不能存檔"),
    ):
        item = SavedItem("slider", {"title": value}, SignalBinding("b1", "y"), Rect(0, 0, 1, 1))
        with pytest.raises(PanelFileError, match=message):
            save_panel(path, PanelFile((item,), {}))
    assert path.read_text("utf-8") == TEXT
    assert [p.name for p in tmp_path.iterdir()] == ["a.lcpanel"]


def test_old_formats_are_upgraded(monkeypatch):
    old = TEXT.replace('"items"', '"元件"')

    def rename(data):
        return {("items" if k == "元件" else k): v for k, v in data.items()}

    monkeypatch.setattr(panelfile, "FORMAT_VERSION", 3)
    monkeypatch.setattr(panelfile, "UPGRADES", {2: rename})
    assert parse_panel(old) == EXAMPLE


def test_files_of_the_first_version_still_open():
    """第 1 版的檔案逐字寫出，由 M2-9 的程式產生。"""
    old = """{
  "format": "labcontrol-panel",
  "format_version": 1,
  "app_version": "0.1.0",
  "blocks": {
    "b2": "控制器"
  },
  "items": [
    {
      "type": "switch",
      "place": [0, 5, 90, 60],
      "binding": {
        "block": "b2",
        "param": "mode",
        "on": "auto",
        "off": -1.5
      },
      "properties": {}
    }
  ]
}
"""
    assert parse_panel(old) == PanelFile((EXAMPLE.items[1],), {"b2": "控制器"})


def test_every_version_has_an_upgrade():
    assert set(panelfile.UPGRADES) == set(range(1, panelfile.FORMAT_VERSION))


def test_numpy_values_are_saved_as_plain_numbers():
    binding = ParamBinding("b1", "value", element=(np.int64(2),), on=np.float64(1.5), off=0)
    item = SavedItem("switch", {"digits": np.int64(3)}, binding, Rect(0, 0, 1, 1))
    (loaded,) = parse_panel(dump_panel(PanelFile((item,), {}))).items
    assert loaded == item and type(loaded.binding.on) is float


def test_the_panel_beside_a_model_has_the_same_name(tmp_path):
    assert panel_path(tmp_path / "馬達.v2.lcmodel") == tmp_path / "馬達.v2.lcpanel"


def test_blocks_that_became_another_block_are_found():
    def items(*ids):
        return [SavedItem("gauge", {}, SignalBinding(x, "y"), Rect(0, 0, 1, 1)) for x in ids]

    model = Model(load_library())
    for name in ("甲", "乙", "丙"):
        model.add("labcontrol.sources.constant", name)
    known = {"b1": "甲", "b2": "舊的乙", "b3": "沒有綁定", "b8": "已刪除"}
    shown = items("b2", "b1", "b8", "b2", "b9")
    assert renamed(shown, model, known) == [("b2", "舊的乙", "乙")]
    group = SignalsBinding(tuple((n, SignalBinding(b, "y")) for n, b in (("x", "b1"), ("z", "b2"))))
    animation = [SavedItem("animation", {}, group, Rect(0, 0, 1, 1))]
    assert renamed(animation, model, known) == [("b2", "舊的乙", "乙")]
    assert bound_names(animation, model, {}) == {"b1": "甲", "b2": "乙"}
    assert bound_names(shown, model, known) == {"b2": "乙", "b1": "甲", "b8": "已刪除"}


def test_arranged_items_always_fit_the_file_format():
    """重疊很多的元件等距排列後，也不會跑到面板的左側或上方以外。"""
    rng = random.Random(9)
    for _ in range(300):
        rects = [
            Rect(rng.randrange(0, 100), rng.randrange(0, 100), *rng.choices((60, 100, 400), k=2))
            for _ in range(rng.randrange(3, 7))
        ]
        for command in ARRANGEMENTS:
            for rect in arrange(command, rects, [(60, 60)] * len(rects)):
                assert rect.x >= 0 and rect.y >= 0
