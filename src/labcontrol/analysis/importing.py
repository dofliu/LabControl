"""把文字檔的表格換成工作區的變數：選擇時間、單位與型別，並檢查缺值和時間的順序。

有疑問的內容預設一律拒絕並指出行號；略過、排序等處理須由使用者指定，做過的處理列在結果中。
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

import numpy as np

from labcontrol.analysis.textfile import (
    MISSING,
    ImportDataError,
    RowProblem,
    Table,
    is_number,
    match_clock,
    plain,
)
from labcontrol.analysis.workspace import Variable, usable_name
from labcontrol.core.errors import LabControlError
from labcontrol.core.signals import EnumSpec
from labcontrol.core.units import Temperature, conversion

UNIFORM_TOLERANCE = 1e-3  # 各時刻和等間隔的差，相對於平均間隔
_GAP = 1.5  # 間隔超過中位數的這個倍數時，可能缺少資料
_MAX_LABELS = 100  # 不同的文字更多時，當成說明文字而不是列舉
_LISTED = 5
_BLANK_LABEL = "缺值"
_ELEMENT = re.compile(r"(?P<base>.+)\((?P<row>[1-9]\d*)(,(?P<column>[1-9]\d*))?\)")
_TIME_TITLE = re.compile(r"時間.*|時刻|日期.*|time.*|timestamp|date.*|t", re.IGNORECASE)


class FieldKind(Enum):
    """一欄的內容。"""

    NUMBER = "數值"
    BOOLEAN = "布林"
    ENUM = "列舉"
    CLOCK = "日期或時刻"
    TEXT = "文字"


class BadData(Enum):
    """遇到不能解讀的內容時的處理。"""

    ERROR = "拒絕匯入"
    SKIP = "略過欄數不符或沒有時間的行，其餘不能解讀的數值當成缺值"


class Repeated(Enum):
    """多筆資料的時間相同時的處理。"""

    ERROR = "拒絕匯入"
    FIRST = "只留最先出現的一筆"
    LAST = "只留最後出現的一筆"


class Backward(Enum):
    """時間倒退時的處理。"""

    ERROR = "拒絕匯入"
    SORT = "依時間排序"
    DROP = "略過早於前面資料的行"


@dataclass(frozen=True)
class Field:
    """要匯入的一個變數。由 ``fields`` 推測，再以 ``dataclasses.replace`` 修改。

    ``columns`` 是 ``Table.columns`` 的位置；向量與矩陣有多欄，``shape`` 是它的維度。
    """

    title: str
    name: str
    columns: tuple[int, ...]
    kind: FieldKind
    unit: str | None = None
    temperature: Temperature | None = None
    shape: tuple[int, ...] = ()


@dataclass(frozen=True)
class TimeAxis:
    """時間欄與處理方式。

    ``unit`` 為 None 時使用檔案所寫的單位；日期與時刻不需要單位，一律由第一筆資料起算。
    ``from_zero`` 表示數值的時間也由第一筆起算；時間是很大的整數時才不會損失精確度。
    ``column`` 是 ``Table.columns`` 的位置，標題重複時用來指定是哪一欄；有它時不使用標題。
    """

    title: str
    unit: str | None = None
    from_zero: bool = False
    repeated: Repeated = Repeated.ERROR
    backward: Backward = Backward.ERROR
    column: int | None = None


@dataclass(frozen=True)
class Timing:
    """時間間隔的檢查結果，單位是秒。``gaps`` 是間隔特別長時，後一筆資料的行號。"""

    count: int
    start: float
    stop: float
    shortest: float
    median: float
    longest: float
    uniform: bool
    gaps: tuple[int, ...]

    def describe(self) -> str:
        text = f"{self.count} 筆，由 {self.start:.6g} 到 {self.stop:.6g} 秒"
        if self.count < 2:
            return text
        if self.uniform:
            return f"{text}，等間隔 {self.median:.6g} 秒"
        text += f"，間隔不固定：{self.shortest:.6g} 到 {self.longest:.6g} 秒"
        text += f"，中位數 {self.median:.6g} 秒"
        if self.gaps:
            text += f"；可能缺少資料：{_listed([f'第 {x} 行之前' for x in self.gaps])}"
        return text


@dataclass(frozen=True, eq=False)
class Imported:
    """匯入的結果。``timing`` 只有指定時間欄時才有；``notes`` 說明推測、略過與改變的內容。"""

    variables: tuple[Variable, ...]
    timing: Timing | None
    notes: tuple[str, ...]


# --- 推測各欄 ---


def fields(table: Table, missing: Iterable[str] = MISSING) -> tuple[Field, ...]:
    """每一欄的名稱、型別與單位。「名稱(1)」「名稱(2)」等連續的欄合成一個向量或矩陣。"""
    blanks = _blanks(missing)
    used: set[str] = set()
    result = []
    for columns, base, shape in _groups(table):
        cells = [c for i in columns for c in table.columns[i].cells]
        first = table.columns[columns[0]]
        kind = _kind(cells, table.format.decimal, blanks)
        name = usable_name(base, used)
        used.add(name)
        unit = first.unit if kind is FieldKind.NUMBER else None
        title = base if shape else first.title
        result.append(Field(title, name, columns, kind, unit, None, shape))
    return tuple(result)


def time_title(table: Table) -> str | None:
    """看起來是時間的欄；只由標題判斷，供介面預先選擇。"""
    return next((c.title for c in table.columns if _TIME_TITLE.fullmatch(c.name)), None)


def _groups(table: Table) -> list[tuple[tuple[int, ...], str, tuple[int, ...]]]:
    """各變數使用的欄、名稱與維度。編號須由 1 開始且依序列出，否則各自成為一個變數。"""
    parsed = []
    for column in table.columns:
        match = _ELEMENT.fullmatch(column.name)
        if match is None:
            parsed.append((column.name, None))
        else:
            index = (int(match["row"]), *([int(match["column"])] if match["column"] else []))
            parsed.append((match["base"], index))
    groups = []
    start = 0
    while start < len(parsed):
        base, index = parsed[start]
        stop = start + 1
        unit = table.columns[start].unit
        while (
            index is not None
            and stop < len(parsed)
            and parsed[stop][0] == base
            and parsed[stop][1] is not None
            and parsed[stop][1] > parsed[stop - 1][1]
            and table.columns[stop].unit == unit
        ):
            stop += 1
        shape = parsed[stop - 1][1]
        # 編號可能極大，欄數相符才逐一比對。
        full = stop - start > 1 and math.prod(shape) == stop - start
        if full and [p[1] for p in parsed[start:stop]] == [
            tuple(i + 1 for i in position) for position in np.ndindex(shape)
        ]:
            groups.append((tuple(range(start, stop)), base, shape))
        else:
            groups += [((i,), table.columns[i].name, ()) for i in range(start, stop)]
        start = stop
    return groups


def _kind(cells: Sequence[str], decimal: str, blanks: frozenset[str]) -> FieldKind:
    """只要有一個數值就視為數值欄，其他內容在匯入時指出來。"""
    if any(is_number(c, decimal) and c.lower() not in blanks for c in cells):
        return FieldKind.NUMBER
    distinct = set(cells)
    values = {c for c in distinct if c.lower() not in blanks}
    if not values:
        return FieldKind.NUMBER
    if all(c.lower() in _BOOLEANS for c in values):
        return FieldKind.BOOLEAN
    if any(match_clock(c) for c in values):
        return FieldKind.CLOCK
    return FieldKind.ENUM if len(distinct) <= _MAX_LABELS else FieldKind.TEXT


# --- 換成變數 ---


def import_table(
    table: Table,
    time: TimeAxis | None = None,
    selected: Sequence[Field] | None = None,
    *,
    bad: BadData = BadData.ERROR,
    missing: Iterable[str] = MISSING,
) -> Imported:
    """換成變數；``selected`` 省略時匯入時間以外的每一欄。

    沒有指定 ``time`` 時，各欄成為一般的陣列。``missing`` 是代表缺值的文字，不分大小寫；
    數值的缺值成為 NaN，列舉的空白成為「缺值」。
    """
    blanks = _blanks(missing)
    every = fields(table, blanks)
    axis = None if time is None else _time_field(every, time)
    chosen = every if selected is None else tuple(selected)
    if axis is not None:
        chosen = tuple(f for f in chosen if f.columns != axis.columns)
    notes = list(table.notes)
    if selected is None:
        other = (FieldKind.CLOCK, FieldKind.TEXT)
        skipped = [f.title for f in chosen if f.kind in other]
        if skipped:
            notes.append(f"沒有匯入不是數值的欄：{'、'.join(skipped)}")
        chosen = tuple(f for f in chosen if f.kind not in other)  # 標題可能重複，不可用來比較
    _check_choices(table, chosen)
    reader = _Reader(table, blanks)
    problems = list(table.problems)
    if problems and bad is BadData.SKIP:
        notes.append(f"略過 {len(problems)} 行欄數不符的資料：{_listed(problems)}")
        problems = []
    values = [reader.read(f) for f in chosen]
    rows, seconds, origin = np.arange(len(table.lines)), None, ""
    if time is not None and axis is not None:
        ticks = reader.ticks(axis, time)
    cell_problems = reader.problems
    if bad is BadData.ERROR:
        problems += cell_problems
        if problems:
            _refuse(problems)
    elif cell_problems:
        notes.append(f"{len(cell_problems)} 處內容不能解讀：{_listed(cell_problems)}")
    if time is not None and axis is not None:
        rows, seconds, origin = _arrange(table, axis, time, ticks, notes)
    if not len(rows):
        raise ImportDataError("沒有可以使用的資料", fix="確認檔案的內容、時間欄與略過的行")
    variables = []
    for field, data in zip(chosen, values, strict=True):
        kept = data.array[rows]
        if data.blank is not None and (count := int(data.blank[rows].sum())):
            notes.append(f"「{field.title}」有 {count} 個缺值")
        variables.append(_variable(table, field, kept, data.enum, seconds, origin))
    timing = None if seconds is None else _timing(seconds, [table.lines[i] for i in rows])
    return Imported(tuple(variables), timing, tuple(notes))


def _check_choices(table: Table, chosen: Sequence[Field]) -> None:
    """名稱與單位的問題在讀取內容之前就指出，不必等待很長的檔案。"""
    owners: dict[str, str] = {}
    for field in chosen:
        if field.kind is FieldKind.NUMBER:
            name = _variable(table, field, np.zeros(field.shape), None, None, "").name
        else:
            name = field.name
        if name in owners:
            raise ImportDataError(
                f"「{owners[name]}」和「{field.title}」的變數名稱都是「{name}」", fix="改用不同的名稱"
            )
        owners[name] = field.title


def _refuse(problems: list[RowProblem]) -> None:
    problems.sort(key=lambda p: p.line)
    raise ImportDataError(
        f"{len(problems)} 處內容不能匯入：{_listed(problems)}",
        fix="修正這些行；內容代表缺值時加入缺值的文字，或指定略過不能解讀的內容",
        problems=problems,
    )


def _variable(
    table: Table,
    field: Field,
    values: np.ndarray,
    enum: EnumSpec | None,
    seconds: np.ndarray | None,
    origin: str,
) -> Variable:
    note = f"匯入自「{table.source}」的「{field.title}」" if table.source else ""
    try:
        return Variable(
            field.name,
            values,
            field.unit,
            seconds,
            field.temperature,
            enum,
            "，".join(x for x in (note, origin) if x),
        )
    except LabControlError as error:
        raise ImportDataError(f"「{field.title}」：{error.reason}", fix=error.fix) from error


@dataclass(frozen=True, eq=False)
class _Data:
    array: np.ndarray
    enum: EnumSpec | None = None
    blank: np.ndarray | None = None  # 每一列的缺值個數


class _Reader:
    """把文字換成數值，並收集不能解讀的地方。"""

    def __init__(self, table: Table, blanks: frozenset[str]) -> None:
        self._table = table
        self._blanks = blanks
        self._decimal = table.format.decimal
        self.problems: list[RowProblem] = []

    def read(self, field: Field) -> _Data:
        columns = [self._table.columns[i] for i in field.columns]
        if field.kind is FieldKind.NUMBER:
            parts = [self._numbers(c.title, c.cells) for c in columns]
            blank = np.sum([np.isnan(p) for p in parts], axis=0)
            return _Data(self._shaped(parts, field), blank=blank)
        if field.kind is FieldKind.BOOLEAN:
            parts = [self._each(c.title, c.cells, _boolean, "不是布林值", False) for c in columns]
            return _Data(self._shaped([np.array(p, bool) for p in parts], field))
        if field.kind is FieldKind.ENUM:
            return self._labels(field, [c.cells for c in columns])
        raise ImportDataError(
            f"「{field.title}」是{field.kind.value}，工作區不能存放",
            fix="不匯入這一欄；日期或時刻可以當成時間欄",
        )

    def _shaped(self, parts: list[np.ndarray], field: Field) -> np.ndarray:
        return np.stack(parts, axis=1).reshape(len(self._table.lines), *field.shape)

    def _labels(self, field: Field, columns: list[tuple[str, ...]]) -> _Data:
        texts = [[plain(c) or _BLANK_LABEL for c in cells] for cells in columns]
        # 依檔案中出現的順序編號；檔案沒有記載原本的整數值。
        order = dict.fromkeys(x for row in zip(*texts, strict=True) for x in row)
        codes = {label: i for i, label in enumerate(order)}
        parts = [np.array([codes[x] for x in t], np.int64) for t in texts]
        enum = EnumSpec(field.name, {i: label for label, i in codes.items()}) if codes else None
        blank = np.sum([[not c for c in cells] for cells in columns], axis=0)
        return _Data(self._shaped(parts, field), enum, blank)

    def _numbers(self, title: str, cells: tuple[str, ...]) -> np.ndarray:
        fast = self._plain_numbers(cells)
        if fast is not None:
            return fast
        return np.array(self._each(title, cells, self._number, "不是數值", np.nan), np.float64)

    def _plain_numbers(self, cells: tuple[str, ...]) -> np.ndarray | None:
        """整欄都是一般的數值時一次換算；其他情形回傳 None，改為逐一檢查。結果和逐一檢查相同。"""
        if self._decimal != "." or any(is_number(x) for x in self._blanks):
            return None
        try:
            values = np.array([float(c) for c in cells])
        except ValueError:
            return None
        if not (np.abs(values) <= 2**53).all() or any("_" in c for c in cells):
            return None
        return values

    def _number(self, cell: str) -> float:
        if cell.lower() in self._blanks:
            return np.nan
        if not is_number(cell, self._decimal):
            raise ValueError
        value = float(cell.replace(",", "."))
        if np.isinf(value) and "n" not in cell.lower():
            raise OverflowError("超過可以表示的範圍")
        if abs(value) > 2**53 and cell.lstrip("+-").isdigit() and int(value) != int(cell):
            raise OverflowError("的位數太多，會損失精確度")
        return value

    def _each(
        self,
        title: str,
        cells: tuple[str, ...],
        parse: Callable[[str], object],
        wrong: str,
        default: object,
    ) -> list:
        result = []
        for line, cell in zip(self._table.lines, cells, strict=True):
            try:
                result.append(parse(cell))
            except (ValueError, OverflowError) as error:
                reason = str(error) if isinstance(error, OverflowError) else wrong
                self.problems.append(_cell_problem(line, title, cell, reason))
                result.append(default)
        return result

    def ticks(self, axis: Field, time: TimeAxis) -> list[Decimal | None]:
        """每一列的時間，單位和檔案相同（日期與時刻為秒）；以十進位保留全部位數。"""
        title, cells = axis.title, self._table.columns[axis.columns[0]].cells
        if axis.kind is FieldKind.CLOCK:
            zones: set[bool] = set()
            dates: set[bool] = set()

            def parse(cell: str) -> Decimal:
                seconds, dated, zoned = _clock(cell)
                dates.add(dated)
                zones.add(zoned)
                return seconds

            result = self._each(title, cells, parse, "不是可以辨識的日期或時刻", None)
            if len(dates) > 1 or len(zones) > 1:
                what = "日期" if len(dates) > 1 else "時區"
                raise ImportDataError(
                    f"時間欄「{title}」只有部分的行有{what}", fix="讓每一行使用相同的寫法"
                )
            return result
        if axis.kind is not FieldKind.NUMBER or axis.shape:
            raise ImportDataError(f"「{title}」不能當成時間", fix="選擇內容是數值或日期時刻的一欄")

        def number(cell: str) -> Decimal:
            blank = cell.lower() in self._blanks
            if blank or not is_number(cell, self._decimal) or "n" in cell.lower():
                raise ValueError
            text = cell.replace(",", ".")
            try:
                value = Decimal(text)
            except ArithmeticError:  # 指數的位數極多
                raise OverflowError("超過可以表示的範圍") from None
            if np.isinf(float(text)):
                raise OverflowError("超過可以表示的範圍")
            return value

        return self._each(title, cells, number, "不是可以使用的時間", None)


_BOOLEANS = {"true": True, "false": False, "1": True, "0": False}


def _boolean(cell: str) -> bool:
    try:
        return _BOOLEANS[cell.lower()]
    except KeyError:
        raise ValueError from None


def _clock(cell: str) -> tuple[Decimal, bool, bool]:
    """秒數，以及是否有日期與時區。沒有日期時由午夜起算。"""
    match = match_clock(cell)
    if match is None:
        raise ValueError
    hour, minute = int(match["hour"]), int(match["minute"])
    second = Decimal(match["second"] or 0)
    half = {"上午": "am", "下午": "pm"}.get(match["half"] or "", (match["half2"] or "").lower())
    if half:
        if match["half"] and match["half2"] or not 1 <= hour <= 12:
            raise ValueError
        hour = hour % 12 + (12 if half == "pm" else 0)
    if hour > 23 or minute > 59 or second >= 60:
        raise ValueError
    days = 0
    if match["year"]:
        days = date(int(match["year"]), int(match["month"]), int(match["day"])).toordinal()
    offset = 0
    if zone := match["zone"]:
        if zone != "Z":
            digits = zone[1:].replace(":", "")
            offset = (int(digits[:2]) * 60 + int(digits[2:])) * (-60 if zone[0] == "-" else 60)
    seconds = days * 86400 + hour * 3600 + minute * 60 - offset
    return seconds + second, bool(match["year"]), zone is not None


# --- 時間 ---


def _arrange(
    table: Table, axis: Field, time: TimeAxis, ticks: list[Decimal | None], notes: list[str]
) -> tuple[np.ndarray, np.ndarray, str]:
    """要保留的列（依時間順序）、各列的秒數，以及時間起點的說明。"""
    title, lines = axis.title, table.lines
    rows = [i for i, t in enumerate(ticks) if t is not None]
    if len(rows) < len(ticks):
        lost = [i for i, t in enumerate(ticks) if t is None]
        notes.append(f"略過 {len(lost)} 行沒有時間的資料：{_rows_text(lines, lost)}")
    if not rows:
        return np.array([], int), np.array([]), ""
    factor = 1.0 if axis.kind is FieldKind.CLOCK else _seconds(title, time.unit or axis.unit)

    late: list[int] = []
    latest = ticks[rows[0]]
    for i in rows:
        if ticks[i] < latest:
            late.append(i)
        latest = max(latest, ticks[i])
    if late:
        if time.backward is Backward.ERROR:
            raise ImportDataError(
                f"時間欄「{title}」有 {len(late)} 行早於前面的資料：{_rows_text(lines, late)}",
                fix="確認是否重新開始記錄或跨過午夜，需要時分成不同的檔案；"
                "只是順序錯亂時指定排序，或指定略過這些行",
                problems=[RowProblem(lines[i], "的時間早於前面的資料") for i in late],
            )
        if time.backward is Backward.SORT:
            rows.sort(key=lambda i: ticks[i])  # 時間相同時維持檔案中的順序
            notes.append(f"依時間排序；{len(late)} 行原本早於前面的資料：{_rows_text(lines, late)}")
        else:
            dropped = set(late)
            rows = [i for i in rows if i not in dropped]
            notes.append(f"略過 {len(late)} 行早於前面的資料：{_rows_text(lines, late)}")

    relative = time.from_zero or axis.kind is FieldKind.CLOCK
    zero = ticks[rows[0]] if relative else Decimal(0)
    seconds = np.array([float(ticks[i] - zero) for i in rows]) * factor
    if not np.isfinite(seconds).all():
        raise ImportDataError(f"時間欄「{title}」的數值太大", fix="確認時間欄與單位")
    same = np.flatnonzero(np.diff(seconds) == 0)
    if len(same):
        # 位數太多時，不同的時間換成浮點數後可能相同；這不是資料重複，不可略過。
        if any(ticks[rows[k]] != ticks[rows[k + 1]] for k in same):
            raise ImportDataError(
                f"時間欄「{title}」的位數太多，不同的時間會變成相同", fix="指定時間由第一筆資料起算"
            )
        repeats = [rows[k + 1] for k in same]
        if time.repeated is Repeated.ERROR:
            raise ImportDataError(
                f"時間欄「{title}」有 {len(repeats)} 行和前一筆的時間相同："
                f"{_rows_text(lines, repeats)}",
                fix="確認時間的位數是否不足；確定重複時，指定保留最先或最後的一筆",
                problems=[RowProblem(lines[i], "的時間和前一筆相同") for i in repeats],
            )
        keep = np.ones(len(rows), bool)
        keep[same + 1 if time.repeated is Repeated.FIRST else same] = False
        rows = [i for i, kept in zip(rows, keep, strict=True) if kept]
        seconds = seconds[keep]
        which = "最先" if time.repeated is Repeated.FIRST else "最後"
        where = _rows_text(lines, repeats)
        notes.append(f"{len(repeats)} 行的時間和前一筆相同，保留{which}的一筆：{where}")
    origin = ""
    if relative:
        # 寫出原本的文字，之後仍能知道實際的時刻。
        first = next(i for i in rows if ticks[i] == zero)
        origin = f"時間由「{table.columns[axis.columns[0]].cells[first]}」起算"
        notes.append(origin)
    return np.array(rows), seconds, origin


def _seconds(title: str, unit: str | None) -> float:
    if unit is None:
        raise ImportDataError(f"時間欄「{title}」沒有單位", fix="指定時間的單位，例如 s 或 ms")
    try:
        return conversion(unit, "s").factor
    except LabControlError as error:
        raise ImportDataError(
            f"時間欄「{title}」的單位「{unit}」不是時間", fix="指定時間的單位，例如 s 或 ms"
        ) from error


def _timing(seconds: np.ndarray, lines: list[int]) -> Timing:
    count = len(seconds)
    start, stop = float(seconds[0]), float(seconds[-1])
    if count < 2:
        return Timing(count, start, stop, 0.0, 0.0, 0.0, False, ())
    steps = np.diff(seconds)
    median = float(np.median(steps))
    period = (stop - start) / (count - 1)
    # 和等間隔的格點比較，檔案中的時間經過捨入時，誤差才不會累積。
    error = np.abs(seconds - (start + period * np.arange(count))).max()
    gaps = tuple(lines[i + 1] for i in np.flatnonzero(steps > _GAP * median))
    uniform = bool(error <= UNIFORM_TOLERANCE * period)
    return Timing(count, start, stop, float(steps.min()), median, float(steps.max()), uniform, gaps)


# --- 共用 ---


def _time_field(every: tuple[Field, ...], time: TimeAxis) -> Field:
    if time.column is None:
        return _find(every, time.title)
    found = next((f for f in every if time.column in f.columns), None)
    if found is None:
        raise ImportDataError(f"檔案沒有第 {time.column + 1} 欄", fix="重新選擇時間欄")
    return found


def _find(every: tuple[Field, ...], title: str) -> Field:
    """標題重複時，以不會重複的 ``Field.name`` 指定。"""
    found = [f for f in every if f.title == title] or [f for f in every if f.name == title]
    if len(found) != 1:
        reason = "有多個" if found else "沒有"
        names = "、".join(f.name for f in found or every)
        raise ImportDataError(f"檔案{reason}欄「{title}」", fix=f"改用其中一個名稱：{names}")
    return found[0]


def _blanks(missing: Iterable[str]) -> frozenset[str]:
    return frozenset(x.strip().lower() for x in missing) | {""}


def _cell_problem(line: int, title: str, cell: str, reason: str) -> RowProblem:
    shown = cell if len(cell) <= 30 else f"{cell[:30]}…"
    content = f"「{shown}」{reason}" if cell else "是空白的"
    return RowProblem(line, f"的「{title}」：{content}" if cell else f"的「{title}」{content}")


def _rows_text(lines: Sequence[int], rows: Sequence[int]) -> str:
    return _listed([f"第 {lines[i]} 行" for i in rows])


def _listed(items: Sequence[object]) -> str:
    text = "、".join(map(str, items[:_LISTED]))
    return text if len(items) <= _LISTED else f"{text}等"
