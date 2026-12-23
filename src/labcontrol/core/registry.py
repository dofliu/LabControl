"""模組註冊表與外掛載入。外掛逐一載入並隔離錯誤，失敗時只停用該外掛並記錄原因。"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from importlib.metadata import EntryPoint, entry_points

from labcontrol.core.block import Block
from labcontrol.core.errors import LabControlError, MissingDependencyError, SpecError
from labcontrol.core.spec import BlockSpec

BLOCK_GROUP = "labcontrol.blocks"
BUILTIN = "內建"
# 內建模組的類型代號開頭；外掛不可使用，以免日後新增的內建模組改變既有模型檔的意義。
RESERVED_PREFIX = "labcontrol."


class PluginError(LabControlError):
    """外掛無法載入。"""


class UnknownBlockError(LabControlError):
    """找不到模型需要的模組類型。"""


@dataclass(frozen=True)
class PluginProblem:
    """一個停用的外掛。原始例外保留在 ``error.__cause__``，供外掛開發者追查。"""

    plugin: str
    error: LabControlError

    def __str__(self) -> str:
        return f"外掛「{self.plugin}」已停用。{self.error}"


class BlockRegistry:
    """類型代號 → 模組類別。依註冊順序列出。"""

    def __init__(self) -> None:
        self._blocks: dict[str, type[Block]] = {}
        self._sources: dict[str, str] = {}
        self.problems: tuple[PluginProblem, ...] = ()

    def __len__(self) -> int:
        return len(self._blocks)

    def __iter__(self) -> Iterator[type[Block]]:
        return iter(self._blocks.values())

    def __contains__(self, type_id: object) -> bool:
        return type_id in self._blocks

    def register(self, classes: Iterable[object], source: str = BUILTIN) -> None:
        """註冊一組模組；任何一個不合規定就全部不註冊。"""
        added: dict[str, type[Block]] = {}
        for cls in classes:
            if not (isinstance(cls, type) and issubclass(cls, Block)):
                raise SpecError(f"「{cls!r}」不是模組類別", fix="提供繼承 Block 的類別，不是實例或函式")
            spec = getattr(cls, "spec", None)
            if not isinstance(spec, BlockSpec):
                raise SpecError(f"類別 {cls.__name__} 沒有規格", fix="在類別中定義 spec")
            type_id = spec.type_id
            if source != BUILTIN and type_id.startswith(RESERVED_PREFIX):
                raise SpecError(
                    f"類型代號的開頭「{RESERVED_PREFIX}」保留給內建模組",
                    fix="改用外掛自己的名稱開頭",
                    block=type_id,
                )
            if type_id in added or type_id in self._blocks:
                owner = self._sources.get(type_id, source)
                raise SpecError(
                    f"類型代號重複，「{owner}」已經使用", fix="改用不同的類型代號", block=type_id
                )
            spec.check_units()
            added[type_id] = cls
        self._blocks.update(added)
        self._sources.update(dict.fromkeys(added, source))

    def get(self, type_id: str) -> type[Block]:
        try:
            return self._blocks[type_id]
        except KeyError:
            raise UnknownBlockError(
                f"找不到模組類型「{type_id}」",
                fix="安裝提供這個模組的外掛；已安裝時執行 labcontrol info 查看停用原因",
            ) from None

    def source(self, type_id: str) -> str:
        """這個模組由誰提供：「內建」或外掛名稱。"""
        self.get(type_id)
        return self._sources[type_id]

    def load_plugins(self) -> None:
        """載入已安裝的模組外掛；須在註冊內建模組之後呼叫，內建模組才能優先。"""

        def accept(loaded: object, source: str) -> None:
            classes = loaded if isinstance(loaded, (list, tuple)) else (loaded,)
            if not classes:
                raise PluginError("外掛沒有提供任何模組", fix="在清單中加入模組類別")
            self.register(classes, source)

        self.problems += load_entry_points(BLOCK_GROUP, accept)


def load_entry_points(
    group: str, accept: Callable[[object, str], None]
) -> tuple[PluginProblem, ...]:
    """逐一載入 ``group`` 的 entry point 並交給 ``accept(物件, 外掛名稱)``，回傳失敗的外掛。

    依名稱排序，讓重複時保留哪一個不受安裝順序影響。
    """
    found = sorted((_plugin_name(entry), entry.value, entry) for entry in entry_points(group=group))
    problems = []
    for name, _, entry in found:
        try:
            accept(entry.load(), name)
        except LabControlError as error:
            problems.append(PluginProblem(name, error))
        except (Exception, SystemExit) as error:  # 外掛可能丟出任何例外，包括呼叫 sys.exit
            problem = _explain(entry, error)
            problem.__cause__ = error
            problems.append(PluginProblem(name, problem))
    return tuple(problems)


def _plugin_name(entry: EntryPoint) -> str:
    package = entry.dist.name if entry.dist is not None else None
    return f"{package or '未知套件'}：{entry.name}"


def _explain(entry: EntryPoint, error: BaseException) -> LabControlError:
    if isinstance(error, ModuleNotFoundError) and error.name:
        own = entry.value.partition(":")[0].strip().partition(".")[0]
        if error.name.partition(".")[0] in (own, "labcontrol"):
            return PluginError(
                f"找不到「{error.name}」，外掛安裝不完整或與這一版 LabControl 不相容",
                fix="更新或重新安裝這個外掛",
            )
        return MissingDependencyError(
            f"缺少 Python 套件「{error.name}」",
            fix="依外掛的說明安裝這個套件（安裝時的名稱可能不同），再重新啟動 LabControl",
        )
    return PluginError(
        f"載入時發生例外（{type(error).__name__}：{error}）",
        fix="更新或移除這個外掛；仍無法解決時，把這段訊息提供給外掛作者",
    )
