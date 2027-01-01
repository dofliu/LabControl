"""元件規格庫：記錄元件的參數與來源，並套用到模型中的模組。不依賴 Qt。

規格檔只記錄查得到的數值。沒有列出的參數一律當作「沒有資料」，套用時保留模型中的值，不猜測。
"""

from __future__ import annotations

import os
import re
import unicodedata
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from labcontrol.apps.levels import Levels
from labcontrol.apps.paramtext import describe_param, value_text
from labcontrol.apps.redesign import same_setting
from labcontrol.core.documents import DocumentFormat, render
from labcontrol.core.errors import LabControlError
from labcontrol.core.hierarchy import SEPARATOR
from labcontrol.core.model import Model
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.spec import BlockSpec, ParamKind, ParamSpec
from labcontrol.core.units import (
    Quantity,
    Temperature,
    UnitError,
    conversion,
    entered_temperature,
    is_temperature,
)

FORMAT = "labcontrol-part"
FORMAT_VERSION = 1
SUFFIX = ".lcpart"
FOLDER_VARIABLE = "LABCONTROL_PARTS"
BUILTIN_FOLDER = Path(__file__).with_name("parts")
NO_DATA = "沒有資料"
PERCENT = "%"


class PartError(LabControlError):
    """元件規格無法讀取、儲存或套用。"""


def default_folder() -> Path:
    """使用者元件的資料夾；可用環境變數 ``LABCONTROL_PARTS`` 指定。"""
    chosen = os.environ.get(FOLDER_VARIABLE, "").strip()
    return Path(chosen).expanduser() if chosen else Path.home() / "LabControl" / "parts"


# --- 元件 ---


class Basis(Enum):
    """數值代表什麼。"""

    TYPICAL = "typical"
    NOMINAL = "nominal"
    MINIMUM = "minimum"
    MAXIMUM = "maximum"

    @property
    def label(self) -> str:
        return _BASIS_LABELS[self]


_BASIS_LABELS = {
    Basis.TYPICAL: "典型值",
    Basis.NOMINAL: "標稱值",
    Basis.MINIMUM: "保證的最小值",
    Basis.MAXIMUM: "保證的最大值",
}


@dataclass(frozen=True)
class Source:
    """數值的出處。自行量測的元件可以沒有網址。"""

    title: str
    url: str
    checked: date


@dataclass(frozen=True)
class Tolerance:
    """公差：數值減 ``minus`` 到加 ``plus``，``unit`` 是 ``%`` 或和數值同類的單位。"""

    minus: float
    plus: float
    unit: str = PERCENT

    def __str__(self) -> str:
        gap = "" if self.unit == PERCENT else " "
        if self.minus == self.plus:
            return f"±{self.plus:g}{gap}{self.unit}"
        return f"−{self.minus:g}／+{self.plus:g}{gap}{self.unit}"


@dataclass(frozen=True)
class PartValue:
    """一個參數的數值。

    ``source`` 是元件的 ``sources`` 的代號，None 表示沒有來源。``conditions`` 是數值成立的條件，
    例如電壓；``quote`` 是資料手冊的原文，供人員核對換算；沒有公差的資料時 ``tolerance`` 是 None。
    """

    value: Any
    basis: Basis = Basis.TYPICAL
    source: str | None = None
    tolerance: Tolerance | None = None
    conditions: str = ""
    quote: str = ""
    note: str = ""


@dataclass(frozen=True)
class Part:
    """一個元件，對應一種模組。``id`` 不因改名或改檔名而改變。"""

    id: str
    name: str
    type_id: str
    type_version: int
    values: Mapping[str, PartValue]
    sources: Mapping[str, Source] = field(default_factory=dict)
    manufacturer: str = ""
    description: str = ""
    builtin: bool = False
    path: Path | None = None

    def __post_init__(self) -> None:
        for name in ("values", "sources"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))


def new_part(
    registry: BlockRegistry,
    name: str,
    type_id: str,
    values: Mapping[str, PartValue],
    sources: Mapping[str, Source] | None = None,
    **extra: str,
) -> Part:
    """建立使用者的元件並檢查；以 ``PartLibrary.add`` 存檔。"""
    version = registry.get(type_id).spec.version
    part = Part(uuid.uuid4().hex, name.strip(), type_id, version, values, sources or {}, **extra)
    check_part(part, registry)
    return part


def check_part(part: Part, registry: BlockRegistry) -> None:
    """確認元件符合模組的參數規格；內建的元件另外要求每個數值都有來源與原文。"""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", part.id):
        raise PartError(f"識別碼「{part.id}」不合規定", fix="使用小寫英文字母、數字、- 與 _")
    if not part.name.strip() or not part.name.isprintable():
        raise PartError(f"名稱「{part.name}」不合規定", fix="填入一行文字，不可空白")
    spec = registry.get(part.type_id).spec
    if spec.version != part.type_version:
        raise PartError(
            f"規格依據第 {part.type_version} 版的「{spec.label}」，這裡是第 {spec.version} 版",
            fix="對照模組的說明確認參數的意義沒有改變後，修改 type_version",
        )
    if not part.values:
        raise PartError("沒有任何參數", fix="至少列出一個查得到的參數")
    for key, source in part.sources.items():
        if not source.title.strip():
            raise PartError(f"來源「{key}」沒有標題", fix="填入資料手冊或量測紀錄的名稱")
        if part.builtin and not re.match(r"https?://\S+$", source.url):
            raise PartError(f"來源「{key}」沒有網址", fix="填入可以查閱的網址")
    params = {param.name: param for param in spec.params}
    for name, value in part.values.items():
        if name not in params:
            raise PartError(
                f"「{spec.label}」沒有參數「{name}」", fix=f"改用其中一項：{'、'.join(params)}"
            )
        _check_value(part, params[name], value)


def _check_value(part: Part, param: ParamSpec, item: PartValue) -> None:
    where = f"參數「{param.label}」"
    if param.kind is ParamKind.TEXT:
        # 文字參數是接線的設定或程式碼，不是元件的規格；別人的規格檔也不能藉此放入程式碼。
        raise PartError(f"{where}是文字，不能列入元件規格", fix="刪除這個參數，在模型中設定")
    if item.source is None:
        if part.builtin:
            raise PartError(f"{where}沒有來源", fix="查不到來源的數值不可收錄")
    elif item.source not in part.sources:
        raise PartError(f"{where}的來源「{item.source}」不在 sources", fix="加入這個來源")
    if part.builtin and not item.quote.strip():
        raise PartError(f"{where}沒有資料手冊的原文", fix="在 quote 填入原文")
    if param.unit not in (None, "1") and not isinstance(item.value, Quantity):
        raise PartError(f"{where}沒有寫明單位", fix=f"寫明單位，例如 {param.unit}")
    param.check(item.value)
    limits(param, item)


def limits(param: ParamSpec, item: PartValue) -> tuple[float, float] | None:
    """由公差計算的下限與上限（SI）；沒有公差的資料時是 None，不假設是 0。"""
    if item.tolerance is None:
        return None
    if item.basis in (Basis.MINIMUM, Basis.MAXIMUM):
        raise PartError(
            f"參數「{param.label}」的公差不能和{item.basis.label}一起使用",
            fix="移除公差，或改用標稱值",
        )
    low, high = (param.check(x) for x in tolerance_ends(param, item.value, item.tolerance))
    return float(low), float(high)


def tolerance_ends(param: ParamSpec, value: Any, tolerance: Tolerance) -> tuple[Any, Any]:
    """``value`` 依公差的下限與上限，保留填寫的單位；已經確認符合參數的規格。"""
    where = f"參數「{param.label}」的公差"
    single = param.kind is ParamKind.REAL or param.kind is ParamKind.ARRAY
    value, unit = (value.value, value.unit) if isinstance(value, Quantity) else (value, None)
    if not single or np.ndim(value) != 0:
        raise PartError(f"{where}只能用於單一的數值", fix="移除公差")
    if not (tolerance.minus >= 0 and tolerance.plus >= 0):
        raise PartError(f"{where}不可以是負數", fix="填入和數值相差的大小")
    if tolerance.unit == PERCENT:
        # 沒有指定單位的參數（例如常數）可以是任何量，由填寫的單位判斷是不是溫度。
        kind = param.unit or unit
        absolute = (
            kind is not None
            and is_temperature(kind)
            and Temperature.ABSOLUTE
            in (param.temperature_of(unit or kind), entered_temperature(unit or kind))
        )
        if absolute:
            raise PartError(f"{where}不能用 %，因為溫度沒有比例", fix="改用溫差，例如 2 K")
        scale = abs(value) / 100
    else:
        thermal = Temperature.DIFFERENCE if is_temperature(tolerance.unit) else None
        try:
            scale = conversion(tolerance.unit, unit or "1", thermal).factor
        except UnitError as error:
            raise PartError(f"{where}的單位有誤：{error.reason}", fix=error.fix) from error
    ends = (value - scale * tolerance.minus, value + scale * tolerance.plus)
    low, high = (x if unit is None else Quantity(x, unit) for x in ends)
    try:
        for end in (low, high):
            param.check(end)
    except LabControlError as error:
        raise PartError(f"{where}使數值超出範圍：{error.reason}", fix=error.fix) from error
    return low, high


# --- 規格檔 ---


def _document() -> DocumentFormat:
    return DocumentFormat(FORMAT, FORMAT_VERSION, SUFFIX, "規格檔", PartError, MappingProxyType({}))


def dump_part(part: Part) -> str:
    document = _document()
    values = {}
    for name, item in part.values.items():
        tolerance = item.tolerance
        values[name] = {
            "value": document.encode(item.value, f"參數「{name}」"),
            "basis": item.basis.value,
            "tolerance": None
            if tolerance is None
            else {
                "minus": float(tolerance.minus),
                "plus": float(tolerance.plus),
                "unit": tolerance.unit,
            },
            "conditions": item.conditions,
            "source": item.source,
            "quote": item.quote,
            "note": item.note,
        }
    data = {
        **document.header,
        "id": part.id,
        "name": part.name,
        "manufacturer": part.manufacturer,
        "description": part.description,
        "type": part.type_id,
        "type_version": part.type_version,
        "sources": {
            key: {"title": s.title, "url": s.url, "checked": s.checked.isoformat()}
            for key, s in part.sources.items()
        },
        "params": values,
    }
    return render(data) + "\n"


def parse_part(text: str, registry: BlockRegistry, *, builtin: bool = False) -> Part:
    document = _document()
    data, _ = document.parse(text)
    document.fields(
        data,
        "檔案",
        format=str,
        format_version=int,
        app_version=str,
        id=str,
        name=str,
        manufacturer=str,
        description=str,
        type=str,
        type_version=int,
        sources=dict,
        params=dict,
    )
    part = Part(
        data["id"],
        data["name"],
        data["type"],
        data["type_version"],
        {name: _parse_value(document, name, item) for name, item in data["params"].items()},
        {key: _parse_source(document, key, item) for key, item in data["sources"].items()},
        data["manufacturer"],
        data["description"],
        builtin,
    )
    check_part(part, registry)
    return part


def _parse_source(document: DocumentFormat, key: str, item: Any) -> Source:
    where = f"來源「{key}」"
    document.fields(item, where, title=str, url=str, checked=str)
    try:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", item["checked"], re.ASCII):
            raise ValueError
        checked = date.fromisoformat(item["checked"])
    except ValueError:
        raise document.invalid("checked", "填入查閱的日期，例如 2027-01-01", where) from None
    return Source(item["title"], item["url"], checked)


def _parse_value(document: DocumentFormat, name: str, item: Any) -> PartValue:
    where, optional = f"參數「{name}」", type(None)
    document.fields(
        item,
        where,
        value=object,
        basis=str,
        tolerance=(dict, optional),
        conditions=str,
        source=(str, optional),
        quote=str,
        note=str,
    )
    try:
        basis = Basis(item["basis"])
    except ValueError:
        options = "、".join(f"{b.value}（{b.label}）" for b in Basis)
        raise document.invalid("basis", f"改用其中一項：{options}", where) from None
    tolerance = item["tolerance"]
    if tolerance is not None:
        number = (int, float)
        document.fields(tolerance, f"{where}的公差", minus=number, plus=number, unit=str)
        tolerance = Tolerance(
            float(tolerance["minus"]), float(tolerance["plus"]), tolerance["unit"]
        )
    return PartValue(
        document.decode(item["value"], "value", where),
        basis,
        item["source"],
        tolerance,
        item["conditions"],
        item["quote"],
        item["note"],
    )


# --- 規格庫 ---


class PartLibrary:
    """內建的元件，加上一個資料夾中使用者的元件（不含子資料夾）。

    無法使用的檔案列在 ``problems``，不影響其他元件。
    """

    def __init__(
        self,
        folder: str | os.PathLike[str],
        registry: BlockRegistry,
        *,
        builtin: Path = BUILTIN_FOLDER,
    ) -> None:
        self.folder = Path(folder)
        self._registry = registry
        self._builtin = builtin
        self._parts: dict[str, Part] = {}
        self.problems: tuple[LabControlError, ...] = ()
        self.reload()

    def reload(self) -> None:
        found: dict[str, Part] = {}
        problems: list[LabControlError] = []
        # 先讀內建的，使用者的檔案才不能悄悄取代有來源的數值。
        for folder, builtin in ((self._builtin, True), (self.folder, False)):
            for path in _files(folder, problems):
                try:
                    part = self._read(path, builtin)
                except LabControlError as error:
                    problems.append(error)
                    continue
                other = found.get(part.id)
                if other is not None:
                    problems.append(
                        PartError(
                            f"「{path.name}」和「{other.path.name}」的識別碼相同，"
                            f"使用「{other.path.name}」",
                            fix="刪除重複的檔案；是另一個元件時，修改檔案中的 id",
                        )
                    )
                    continue
                found[part.id] = part
        self._parts = _ordered(found)
        self.problems = tuple(problems)

    def _read(self, path: Path, builtin: bool) -> Part:
        part = _document().read(path, lambda t: parse_part(t, self._registry, builtin=builtin))
        return replace(part, path=path)

    @property
    def parts(self) -> tuple[Part, ...]:
        """依名稱排列。"""
        return tuple(self._parts.values())

    def get(self, part_id: str) -> Part | None:
        return self._parts.get(part_id)

    def search(self, text: str = "", type_id: str | None = None) -> tuple[Part, ...]:
        """名稱、製造商、說明或模組名稱含有全部的字詞；不分大小寫與全形半形。"""
        words = _plain(text).split()
        return tuple(
            part
            for part in self.parts
            if type_id in (None, part.type_id) and all(w in self._text(part) for w in words)
        )

    def _text(self, part: Part) -> str:
        label = self._registry.get(part.type_id).spec.label
        return _plain(f"{part.name}\n{part.manufacturer}\n{part.description}\n{label}\n{part.id}")

    def add(self, part: Part) -> Part:
        """把元件存入使用者的資料夾；不取代已有的元件。"""
        part = replace(part, builtin=False)
        check_part(part, self._registry)
        if part.id in self._parts:
            raise PartError("規格庫已經有這個元件", fix="要存成另一個元件時，使用不同的識別碼")
        if any(other.name == part.name for other in self.parts):
            raise PartError(f"規格庫已經有「{part.name}」", fix="改用其他名稱，才能分辨")
        text = dump_part(part)
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise PartError(
                f"無法建立規格庫的資料夾「{self.folder}」：{error.strerror or error}",
                fix=f"確認有寫入權限，或以環境變數 {FOLDER_VARIABLE} 指定其他資料夾",
            ) from error
        path = self.folder / f"{part.id}{SUFFIX}"
        if path.exists():
            raise PartError(f"檔案已經存在：{path}", fix="移走這個檔案，或重新讀取規格庫")
        _document().write(path, text)
        saved = self._read(path, False)
        self._parts = _ordered({**self._parts, saved.id: saved})
        return saved


def _files(folder: Path, problems: list[LabControlError]) -> list[Path]:
    try:
        return sorted(p for p in folder.iterdir() if p.suffix.lower() == SUFFIX)
    except FileNotFoundError:
        return []  # 還沒有加入任何元件
    except OSError as error:
        problems.append(
            PartError(
                f"無法讀取規格庫「{folder}」：{error.strerror or error}",
                fix="確認它是資料夾且有讀取權限",
            )
        )
        return []


def _ordered(parts: Mapping[str, Part]) -> dict[str, Part]:
    return dict(sorted(parts.items(), key=lambda item: (item[1].name, item[0])))


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


# --- 套用到模組 ---


@dataclass(frozen=True)
class Row:
    """套用前後的一個參數。``item`` 為 None 表示規格庫沒有資料，保留模型中的值。

    ``listed`` 表示模型中有寫出這個參數；沒有寫出時，``current`` 是模組的預設值。
    """

    param: ParamSpec
    current: Any
    item: PartValue | None
    listed: bool = True

    @property
    def changed(self) -> bool:
        """套用後會不會改變；只有單位的寫法不同時是相同的值，保留模型的寫法。"""
        if self.item is None:
            return False
        try:
            current = self.param.check(self.current)
        except LabControlError:  # 模型中的值不合規定，套用後就能使用
            return True
        return not same_setting(self.param, current, self.param.check(self.item.value))

    @property
    def current_text(self) -> str:
        """模型中的值；單位和元件不同時，先列出換算成元件的單位的數值，才能直接比較。"""
        text = entered_text(self.param, self.current)
        wanted = None if self.item is None else self.item.value
        if not isinstance(wanted, Quantity) or self.param.unit is None:
            return text
        if isinstance(self.current, Quantity) and self.current.unit == wanted.unit:
            return text
        try:
            scale = conversion(wanted.unit, self.param.unit, self.param.temperature)
            value = scale.invert(np.asarray(self.param.check(self.current)))
        except LabControlError:
            return text
        bare = replace(self.param, unit=None, temperature=None)
        return f"{describe_param(bare, value)} {wanted.unit}（{text}）"


def entered_text(param: ParamSpec, value: Any) -> str:
    """模型或規格中填寫的值，保留原本的單位。"""
    if isinstance(value, Quantity):
        return f"{value_text(value.value)} {value.unit}"
    try:
        return describe_param(param, param.check(value))
    except LabControlError:
        return str(value)


def compare(model: Model, path: str, part: Part) -> tuple[Row, ...]:
    """列出模組的全部參數，以及套用後會不會改變；不修改模型。"""
    node = model.find(path)
    if node.type_id != part.type_id:
        wanted = model.registry.get(part.type_id).spec.label
        raise PartError(
            f"「{part.name}」不能套用到這種模組", fix=f"選擇「{wanted}」模組", block=node.name
        )
    spec: BlockSpec = model.registry.get(part.type_id).spec
    return tuple(
        Row(
            p,
            node.params.get(p.name, p.default),
            part.values.get(p.name),
            p.name in node.params,
        )
        for p in spec.params
    )


def new_values(rows: tuple[Row, ...]) -> dict[str, Any]:
    """套用時要寫入模型的參數；和預設值相同但沒有寫出的也寫入，才不會隨預設值改變。"""
    return {
        row.param.name: row.item.value
        for row in rows
        if row.changed or (row.item is not None and not row.listed)
    }


def apply(model: Model, path: str, part: Part) -> tuple[Row, ...]:
    """把元件的數值填入 ``path`` 的模組，回傳套用前的比較；失敗時模型不變。

    規格庫沒有資料的參數、名稱、位置與連線都不變。
    """
    check_part(part, model.registry)
    rows = compare(model, path, part)
    changes = new_values(rows)
    if changes:
        levels = Levels(model)
        *outer, block_id = path.split(SEPARATOR)
        levels.open(tuple(outer))
        levels.model.set_params(block_id, changes)
        levels.commit()
    return rows


def tolerance_text(param: ParamSpec, item: PartValue) -> str:
    """公差；這種數值不會有公差時是空白。"""
    if item.tolerance is not None:
        return str(item.tolerance)
    if param.kind is not ParamKind.REAL or item.basis in (Basis.MINIMUM, Basis.MAXIMUM):
        return ""
    return NO_DATA


def evidence(part: Part, param: ParamSpec) -> str:
    """一個參數的依據：數值的種類、公差、條件、原文、備註與來源。"""
    item = part.values.get(param.name)
    if item is None:
        return f"{param.label}：規格庫{NO_DATA}，套用時保留模型中的值。請確認它適合這個元件。"
    lines = [f"{param.label}：{entered_text(param, item.value)}（{item.basis.label}）"]
    tolerance, ends = tolerance_text(param, item), limits(param, item)
    if ends is not None:
        low, high = (describe_param(param, end) for end in ends)
        tolerance = f"{tolerance}，即 {low} 到 {high}"
    source = None if item.source is None else part.sources[item.source]
    where = "沒有來源" if source is None else f"{source.title}（{source.checked} 查閱）"
    for title, text in (
        ("公差", tolerance),
        ("條件", item.conditions),
        ("原文", item.quote),
        ("備註", item.note),
        ("來源", where),
        ("網址", "" if source is None else source.url),
    ):
        if text:
            lines.append(f"{title}：{text}")
    return "\n".join(lines)


def describe(part: Part, registry: BlockRegistry) -> str:
    """元件的全部內容，包含沒有資料的參數。"""
    spec = registry.get(part.type_id).spec
    origin = "內建" if part.builtin else "使用者加入"
    lines = [f"{part.name}（{part.id}，{origin}）", f"模組：{spec.label}"]
    if part.manufacturer:
        lines.append(f"製造商：{part.manufacturer}")
    lines += part.description.splitlines()
    for param in spec.params:
        item = part.values.get(param.name)
        if item is None:
            lines.append(f"  {param.label}：{NO_DATA}")
            continue
        tolerance = tolerance_text(param, item)
        tolerance = tolerance and f"公差{tolerance if tolerance == NO_DATA else f' {tolerance}'}"
        source = "沒有來源" if item.source is None else f"來源 {item.source}"
        facts = [item.basis.label, tolerance, item.conditions, source]
        lines.append(f"  {param.label}：{item.value}（{'，'.join(x for x in facts if x)}）")
        if item.quote:
            lines.append(f"    原文：{item.quote}")
        if item.note:
            lines.append(f"    {item.note}")
    for key, source in part.sources.items():
        lines.append(f"來源 {key}：{source.title}（{source.checked} 查閱）{source.url}".rstrip())
    return "\n".join(lines)
