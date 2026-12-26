"""模組註冊與外掛。外掛測試使用真正的套件安裝資訊（dist-info），不模擬 importlib。"""

import subprocess
import sys

import pytest

from labcontrol.blocks import library
from labcontrol.core.block import Block
from labcontrol.core.errors import MissingDependencyError, SpecError
from labcontrol.core.registry import (
    BLOCK_GROUP,
    BUILTIN,
    BlockRegistry,
    PluginError,
    UnknownBlockError,
)
from labcontrol.core.spec import BlockSpec, ParamSpec
from labcontrol.core.units import Temperature


def make(type_id, **kwargs):
    spec = BlockSpec(type_id, "名稱", "測試", "說明", **kwargs)
    return type("Sample", (Block,), {"spec": spec})


SOURCE = """
from labcontrol.core.block import Block
from labcontrol.core.spec import BlockSpec

def make(type_id):
    return type("Sample", (Block,), {{"spec": BlockSpec(type_id, "名稱", "測試", "說明")}})

{body}
"""


@pytest.fixture
def install(tmp_path, monkeypatch):
    """在暫存目錄安裝外掛：``install(名稱, 程式內容, entry point 指向的物件)``。"""
    monkeypatch.syspath_prepend(str(tmp_path))
    loaded = set(sys.modules)

    def add(name, body, target="BLOCKS", group=BLOCK_GROUP):
        (tmp_path / f"{name}.py").write_text(SOURCE.format(body=body), encoding="utf-8")
        info = tmp_path / f"{name}-1.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
        value = f"{name}:{target}" if target else name
        (info / "entry_points.txt").write_text(f"[{group}]\nmain = {value}\n")
        return tmp_path

    yield add
    for name in set(sys.modules) - loaded:
        if name.startswith("lcp_"):
            del sys.modules[name]


def load(*builtins):
    registry = BlockRegistry()
    registry.register(builtins)
    registry.load_plugins()
    return registry


# --- 註冊表 ---


def test_register_get_and_order():
    first, second = make("labcontrol.b"), make("labcontrol.a")
    registry = BlockRegistry()
    registry.register([first, second])
    assert list(registry) == [first, second]
    assert len(registry) == 2
    assert "labcontrol.a" in registry and "labcontrol.c" not in registry
    assert registry.get("labcontrol.a") is second
    assert registry.source("labcontrol.a") == BUILTIN


def test_unknown_type_explains_what_to_do():
    with pytest.raises(UnknownBlockError, match="x.y") as caught:
        BlockRegistry().get("x.y")
    assert "外掛" in caught.value.fix


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        (make("t.good"), "類型代號重複"),
        (make("t.unit", params=(ParamSpec("p", "速度", 1.0, unit="rpm"),)), "不是 SI 單位"),
        (make("t.kelvin", params=(ParamSpec("p", "溫度", 1.0, unit="K"),)), "temperature"),
        (Block, "沒有規格"),
        (make("t.x")("實例"), "不是模組類別"),
        (int, "不是模組類別"),
        (None, "不是模組類別"),
    ],
)
def test_invalid_block_rejects_the_whole_group(bad, reason):
    registry = BlockRegistry()
    with pytest.raises(SpecError, match=reason):
        registry.register([make("t.good"), bad])
    assert len(registry) == 0


def test_temperature_with_declared_meaning_is_accepted():
    param = ParamSpec("p", "溫度", 300.0, unit="K", temperature=Temperature.ABSOLUTE)
    registry = BlockRegistry()
    registry.register([make("t.kelvin", params=(param,))])
    assert "t.kelvin" in registry


# --- 外掛 ---


def test_plugin_blocks_are_loaded_with_their_source(install):
    install("lcp_many", 'BLOCKS = [make("many.a"), make("many.b")]')
    install("lcp_one", 'One = make("one.a")', "One")
    registry = load(make("labcontrol.a"))
    assert [c.spec.type_id for c in registry] == ["labcontrol.a", "many.a", "many.b", "one.a"]
    assert registry.source("many.b") == "lcp_many：main"
    assert registry.problems == ()


@pytest.mark.parametrize(
    ("body", "target", "error_type", "reason"),
    [
        ("import lcp_absent.sub", "BLOCKS", MissingDependencyError, "缺少 Python 套件「lcp_absent"),
        ("import lcp_bad.sub", "BLOCKS", PluginError, "安裝不完整"),
        ("import labcontrol.removed", "BLOCKS", PluginError, "不相容"),
        ("raise ModuleNotFoundError('自訂訊息')", "BLOCKS", PluginError, "自訂訊息"),
        ("from math import nothing", "BLOCKS", PluginError, "ImportError"),
        ("raise RuntimeError('壞掉了')", "BLOCKS", PluginError, "RuntimeError：壞掉了"),
        ("raise SystemExit(3)", "BLOCKS", PluginError, "SystemExit"),
        ("def broken(:", "BLOCKS", PluginError, "SyntaxError"),
        ("", "BLOCKS", PluginError, "AttributeError"),
        ("", None, SpecError, "不是模組類別"),
        ("BLOCKS = []", "BLOCKS", PluginError, "沒有提供任何模組"),
        ("BLOCKS = [make('Bad')]", "BLOCKS", SpecError, "類型代號"),
        ("BLOCKS = [make('ok.a'), make('labcontrol.b')]", "BLOCKS", SpecError, "保留給內建"),
        ("BLOCKS = [make('ok.a'), make('good.a')]", "BLOCKS", SpecError, "重複"),
    ],
)
def test_only_the_faulty_plugin_is_disabled(install, body, target, error_type, reason):
    install("lcp_bad", body, target)
    # 名稱排序在前後各放一個正常外掛，確認前後都不受影響。
    install("lcp_a", 'BLOCKS = [make("good.a")]')
    install("lcp_z", 'BLOCKS = [make("good.z")]')
    registry = load()
    assert [c.spec.type_id for c in registry] == ["good.a", "good.z"]
    (problem,) = registry.problems
    assert problem.plugin == "lcp_bad：main"
    assert type(problem.error) is error_type
    assert reason in str(problem)
    assert "修正方式" in str(problem)


def test_unexpected_exception_is_kept_for_plugin_authors(install):
    install("lcp_bad", "1 / 0")
    (problem,) = load().problems
    assert isinstance(problem.error.__cause__, ZeroDivisionError)


def test_user_interrupt_is_not_treated_as_a_plugin_problem(install):
    install("lcp_bad", "raise KeyboardInterrupt")
    with pytest.raises(KeyboardInterrupt):
        load()


def test_built_in_block_wins_over_plugin(install):
    # 內建代號實際上都有保留開頭；這裡放寬，單獨檢查重複時的先後順序。
    install("lcp_copy", 'BLOCKS = [make("shared.a")]')
    builtin = make("shared.a")
    registry = load(builtin)
    assert registry.get("shared.a") is builtin
    (problem,) = registry.problems
    assert "「內建」已經使用" in str(problem)


def test_duplicate_between_plugins_does_not_depend_on_install_order(install):
    install("lcp_z", 'BLOCKS = [make("shared.a")]')
    install("lcp_a", 'BLOCKS = [make("shared.a")]')
    registry = load()
    assert registry.source("shared.a") == "lcp_a：main"
    (problem,) = registry.problems
    assert problem.plugin == "lcp_z：main" and "lcp_a：main" in str(problem)


def test_other_groups_are_ignored(install):
    install("lcp_driver", "raise RuntimeError", group="labcontrol.drivers")
    registry = load()
    assert len(registry) == 0 and registry.problems == ()


# --- 模組庫與命令列 ---


def test_every_built_in_block_uses_the_reserved_prefix():
    registry = library.load_library()
    built_in = [c.spec.type_id for c in registry if registry.source(c.spec.type_id) == BUILTIN]
    assert len(built_in) == len(library.BUILTIN_BLOCKS)
    assert all(name.startswith("labcontrol.") for name in built_in)


def test_program_starts_and_reports_disabled_plugins(install):
    install("lcp_good", 'BLOCKS = [make("good.a")]')
    install("lcp_missing", "import lcp_absent")
    install("lcp_error", "raise RuntimeError('壞掉了')")
    path = install("lcp_same", 'BLOCKS = [make("good.a")]')
    code = f"import sys; sys.path.insert(0, {str(path)!r}); from labcontrol.cli import main; "
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", code + "sys.exit(main(['info']))"],
        capture_output=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    assert "外掛「lcp_good：main」：1 個" in result.stdout
    disabled = [line for line in result.stdout.splitlines() if line.startswith("[停用] 外掛「lcp_")]
    assert len(disabled) == 3
    assert "RuntimeError：壞掉了" in disabled[0]
    assert "缺少 Python 套件「lcp_absent」" in disabled[1]
    assert "類型代號重複" in disabled[2]
