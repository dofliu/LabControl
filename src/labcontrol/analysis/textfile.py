"""把 CSV 等文字檔解讀成表格：編碼、分隔、標題列、單位列與每一列的行號。

這裡只負責切開文字並推測格式，不改變任何內容；換成數值與變數在 ``importing``。
"""

from __future__ import annotations

import codecs
import csv
import io
import itertools
import os
import re
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from labcontrol.core.errors import LabControlError
from labcontrol.core.units import Temperature, UnitError, conversion, is_temperature

ENCODINGS = {
    "utf-8": "UTF-8",
    "cp950": "Big5（繁體中文）",
    "utf-16": "UTF-16",
    "cp1252": "西歐語系",
    "gb18030": "GB 18030（簡體中文）",
    "cp932": "Shift JIS（日文）",
}
DELIMITERS = {",": "逗號", "\t": "定位字元（Tab）", ";": "分號", "|": "直線", " ": "空白"}
MISSING = ("", "nan", "na", "n/a", "#n/a", "null", "none", "-", "--")

_SHOWN = 100  # 列出有問題的行時，最多顯示的字數
_SAMPLE_ROWS = 200
_SAMPLE_LINES = 2000  # 包含空行
_COMMENT = re.compile(r"^\s*[#%]+\s+(?=\S)")
_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?|[+-]?(inf|infinity)", re.IGNORECASE)
_CLOCK = re.compile(
    r"((?P<year>\d{4})[-/](?P<month>\d{1,2})[-/](?P<day>\d{1,2})[T ]\s*)?"
    r"((?P<half>上午|下午)\s*)?(?P<hour>\d{1,2}):(?P<minute>\d{2})"
    r"(:(?P<second>\d{2}(\.\d+)?))?(\s*(?P<half2>[AaPp][Mm]))?"
    r"\s*(?P<zone>Z|[+-]\d{2}:?\d{2})?"
)
_TITLE = re.compile(r"(?P<name>.*?)\s*(\[(?P<square>[^\[\]]*)\]|[(（](?P<round>[^()（）]*)[)）])")
_CHINESE_UNITS = {
    "秒": "s",
    "毫秒": "ms",
    "微秒": "us",
    "分": "min",
    "分鐘": "min",
    "小時": "h",
    "度": "deg",
    "公尺": "m",
    "公分": "cm",
    "公厘": "mm",
    "毫米": "mm",
    "伏特": "V",
    "安培": "A",
}


@dataclass(frozen=True)
class RowProblem:
    """檔案中一個不能使用的地方；``line`` 由 1 起算，和文字編輯器顯示的行號相同。

    ``content`` 是該行的內容，只有欄數不符、因此沒有收入表格的行才有。
    """

    line: int
    reason: str
    content: str = ""

    def __str__(self) -> str:
        return f"第 {self.line} 行{self.reason}"


class ImportDataError(LabControlError):
    """資料檔無法讀取，或內容不能直接使用。``problems`` 逐一列出有問題的行。"""

    def __init__(self, reason: str, *, fix: str, problems: Sequence[RowProblem] = ()) -> None:
        super().__init__(reason, fix=fix)
        self.problems = tuple(problems)


@dataclass(frozen=True)
class TextFormat:
    """文字檔的寫法。行號由 1 起算；沒有標題列或單位列時是 None。

    ``delimiter`` 為空白時，連續的空白與定位字元視為一個分隔。
    """

    encoding: str = "utf-8"
    delimiter: str = ","
    decimal: str = "."
    header_line: int | None = 1
    unit_line: int | None = None
    data_line: int = 2

    def __post_init__(self) -> None:
        def check(valid: bool, reason: str, fix: str) -> None:
            if not valid:
                raise ImportDataError(reason, fix=fix)

        check(
            self.encoding in ENCODINGS,
            f"不支援編碼「{self.encoding}」",
            f"改用 {'、'.join(ENCODINGS)}，或以其他軟體另存為 UTF-8",
        )
        check(
            self.delimiter in DELIMITERS,
            f"不支援以「{self.delimiter}」分隔",
            f"改用{'、'.join(DELIMITERS.values())}",
        )
        check(
            self.decimal in (".", ",") and self.decimal != self.delimiter,
            f"小數點「{self.decimal}」不能使用",
            "使用 . 或 ,，且不可和分隔字元相同",
        )
        lines = [x for x in (self.header_line, self.unit_line, self.data_line) if x is not None]
        check(
            all(type(x) is int and x >= 1 for x in lines) and lines == sorted(set(lines)),
            "標題、單位與資料的行號順序不正確",
            "行號由 1 起算，依標題、單位、資料的順序遞增",
        )

    def describe(self) -> str:
        header = "沒有標題列" if self.header_line is None else f"標題在第 {self.header_line} 行"
        unit = "" if self.unit_line is None else f"，單位在第 {self.unit_line} 行"
        return (
            f"{ENCODINGS[self.encoding]}，以{DELIMITERS[self.delimiter]}分隔，"
            f"小數點是「{self.decimal}」，{header}{unit}，資料由第 {self.data_line} 行開始"
        )


@dataclass(frozen=True)
class Column:
    """檔案中的一欄。``cells`` 是去除前後空白的原始文字，``unit`` 是標題或單位列所寫的單位。"""

    title: str
    name: str
    unit: str | None
    cells: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class Table:
    """解讀後的檔案。``lines[i]`` 是各欄第 i 筆資料所在的行號。

    ``problems`` 是欄數不符而沒有收入 ``columns`` 的行；``notes`` 說明推測與略過的內容。
    """

    source: str
    format: TextFormat
    columns: tuple[Column, ...]
    lines: tuple[int, ...]
    problems: tuple[RowProblem, ...]
    notes: tuple[str, ...]


# --- 讀取 ---


def read_table(path: str | os.PathLike[str], format: TextFormat | None = None) -> Table:
    """讀取文字檔；沒有指定 ``format`` 時由內容推測，結果在 ``Table.format``。"""
    path = Path(path)
    data = read_data(path)
    try:
        return parse_table(data, format, path.name)
    except ImportDataError as error:
        raise ImportDataError(
            f"無法匯入「{path.name}」：{error.reason}", fix=error.fix, problems=error.problems
        ) from error


def read_data(path: str | os.PathLike[str]) -> bytes:
    try:
        return Path(path).read_bytes()
    except OSError as error:
        raise ImportDataError(
            f"無法讀取「{path}」：{error.strerror or error}", fix="確認檔案存在且有讀取權限"
        ) from error


def parse_table(data: bytes, format: TextFormat | None = None, source: str = "") -> Table:
    """和 ``read_table`` 相同，直接使用檔案的內容。"""
    notes: list[str] = []
    if format is None:
        format, notes = detect_format(data)
    text = _decode(data, format.encoding)
    titles = _single_row(text, format, format.header_line)
    units = _single_row(text, format, format.unit_line)
    rows, lines, problems, blank = _rows(text, format, titles)
    if not rows and not problems:
        raise ImportDataError(
            f"由第 {format.data_line} 行開始沒有資料", fix="確認檔案的內容與資料開始的行號"
        )
    width = len(titles or (rows[0] if rows else ()))
    if units and len(units) != width:
        raise ImportDataError(
            f"單位列（第 {format.unit_line} 行）有 {len(units)} 欄，標題有 {width} 欄",
            fix="讓兩者的欄數相同，或指定沒有單位列",
        )
    contents = list(zip(*rows, strict=True)) or [()] * width
    columns = []
    for i, cells in enumerate(contents):
        title = titles[i] if titles else f"欄{i + 1}"
        if titles and not title and not any(cells):
            continue  # 每一行結尾多一個分隔字元時，最後一欄是空的
        column, note = _column(title or f"欄{i + 1}", units[i] if units else None, cells)
        columns.append(column)
        notes += note
    if blank:
        notes.append(f"略過 {blank} 行只有分隔字元的資料")
    return Table(source, format, tuple(columns), tuple(lines), tuple(problems), tuple(notes))


def _rows(
    text: str, format: TextFormat, titles: list[str]
) -> tuple[list[list[str]], list[int], list[RowProblem], int]:
    """資料的部分。沒有標題列時，欄數以多數的行為準；只有標題列結尾多一個分隔字元時移除它。"""
    found = list(_split(text, format, format.data_line))
    usual = Counter(len(cells) for _, cells in found).most_common(1)[0][0] if found else 0
    while len(titles) > usual > 0 and not titles[-1]:
        titles.pop()
    width = len(titles) or usual
    rows, lines, problems, blank = [], [], [], 0
    for line, cells in found:
        if not any(cells):
            blank += 1
            continue
        cells = _trimmed(cells, width)
        if len(cells) != width:
            reason = f"有 {len(cells)} 欄，應為 {width} 欄"
            problems.append(RowProblem(line, reason, _shown(cells, format.delimiter)))
            continue
        rows.append(cells)
        lines.append(line)
    return rows, lines, problems, blank


def _shown(cells: list[str], delimiter: str) -> str:
    text = delimiter.join(c[:_SHOWN] for c in cells[:_SHOWN])
    return text if len(text) <= _SHOWN else f"{text[:_SHOWN]}…"


def _split(text: str, format: TextFormat, first: int) -> Iterator[tuple[int, list[str]]]:
    """由第 ``first`` 行開始，逐列回傳行號與各欄；沒有內容的行略過。引號內可以換行。"""
    stream = itertools.islice(io.StringIO(text, newline=""), first - 1, None)
    if format.delimiter == " ":
        for line, content in enumerate(stream, first):
            if cells := _words(content):
                yield line, cells
        return
    reader = csv.reader(stream, delimiter=format.delimiter, strict=True, skipinitialspace=True)
    while True:
        line = first + reader.line_num
        try:
            cells = next(reader)
        except StopIteration:
            return
        except csv.Error as error:
            raise ImportDataError(
                f"第 {line} 行的雙引號不成對，或內容過長",
                fix="補上或移除雙引號；確認分隔字元正確",
                problems=[RowProblem(line, "的雙引號不成對，或內容過長")],
            ) from error
        if cells and (len(cells) > 1 or cells[0].strip()):
            yield line, [c.strip() for c in cells]


def _trimmed(cells: list[str], width: int) -> list[str]:
    """移除結尾多出的分隔字元；多出的部分有內容時不變。"""
    return cells if any(cells[width:]) else cells[:width]


def _words(line: str) -> list[str]:
    """以空白切開；``t [s]`` 的單位和前面的名稱是同一欄。"""
    return re.sub(r"\s+(?=\[[^\[\]]*\])", "", line).split()


def _single_row(text: str, format: TextFormat, line: int | None) -> list[str]:
    """標題列或單位列；行首的註解符號（例如 NumPy 寫出的 ``# t x``）不算內容。"""
    if line is None:
        return []
    rest = "".join(itertools.islice(io.StringIO(text, newline=""), line - 1, None))
    found, cells = next(_split(_COMMENT.sub("", rest, count=1), format, 1), (0, []))
    if found != 1:
        raise ImportDataError(f"第 {line} 行沒有內容", fix="改用標題列或單位列所在的行號")
    return [plain(c) for c in cells]


def plain(text: str) -> str:
    """移除為了避免試算表當成公式而加上的單引號，和 LabControl 匯出的寫法相反。"""
    return text[1:] if text[:1] == "'" and text[1:2] in tuple("=+-@") else text


# --- 標題與單位 ---


def _column(title: str, unit: str | None, cells: tuple[str, ...]) -> tuple[Column, list[str]]:
    title = " ".join(title.split())
    name, notes = title, []
    if unit is None and (match := _TITLE.fullmatch(title)):
        written = match["square"] if match["square"] is not None else match["round"]
        known = known_unit(written)
        # 圓括號也用來寫編號與說明，例如「向量(1)」；方括號則只用來寫單位。
        if match["square"] is not None or (known and not written.strip().isdigit()):
            name, unit = match["name"] or title, written
    elif unit is not None:
        unit = unit.strip("[]()（） ")
    if not unit or not unit.strip():
        return Column(title, name, None, cells), notes
    known = known_unit(unit)
    if known is None:
        notes.append(f"「{name}」的單位「{unit}」無法辨識，視為未指定")
    return Column(title, name, known, cells), notes


def known_unit(text: str) -> str | None:
    """可以使用的單位；中文的常用單位換成符號，無法辨識時是 None。"""
    text = _CHINESE_UNITS.get(text.strip(), text.strip())
    try:
        # 這裡只確認單位可以換算，還不需要知道是溫度或溫差。
        conversion(text, temperature=Temperature.DIFFERENCE if is_temperature(text) else None)
    except UnitError:
        return None
    return text


# --- 編碼 ---


def _decode(data: bytes, encoding: str) -> str:
    if data.startswith((b"PK\x03\x04", b"\xd0\xcf\x11\xe0")):
        raise ImportDataError(
            "這不是文字檔，可能是 Excel 活頁簿", fix="在 Excel 中另存為「CSV UTF-8」後再匯入"
        )
    try:
        text = data.decode("utf-8-sig" if encoding == "utf-8" else encoding)
    except UnicodeDecodeError as error:
        before = error.object[: error.start].decode(encoding, errors="replace")
        line = sum(1 for _ in io.StringIO(before + "x", newline=""))
        name = ENCODINGS[encoding]
        raise ImportDataError(
            f"第 {line} 行有不屬於 {name} 的內容",
            fix="改用其他編碼，或以文字編輯器修正該行後另存為 UTF-8",
            problems=[RowProblem(line, f"有不屬於 {name} 的內容")],
        ) from error
    if "\0" in text:
        raise ImportDataError(
            "檔案含有文字檔不會有的空字元", fix="確認選擇的是文字檔；以其他軟體另存為 UTF-8"
        )
    return text


def _guess_encoding(data: bytes) -> tuple[str, list[str]]:
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16", []
    for encoding in ("utf-8", "cp950"):
        try:
            data.decode(encoding)
        except UnicodeDecodeError:
            continue
        # 其他語系的內容也可能剛好符合 Big5，因此請使用者確認。
        note = [] if encoding == "utf-8" else ["編碼推測為 Big5；標題或單位不正確時改用其他編碼"]
        return encoding, note
    return "utf-8", []  # 之後以 UTF-8 解讀時指出第幾行不正確


# --- 推測格式 ---


def is_number(text: str, decimal: str = ".") -> bool:
    if decimal == ",":
        if "." in text:
            return False
        text = text.replace(",", ".")
    return _NUMBER.fullmatch(text) is not None


def match_clock(text: str) -> re.Match[str] | None:
    """時刻或日期時間，例如 ``10:00:01.5``、``2026/12/26 上午 10:00:01``。"""
    return _CLOCK.fullmatch(text)


def detect_format(
    data: bytes,
    *,
    encoding: str | None = None,
    delimiter: str | None = None,
    decimal: str | None = None,
) -> tuple[TextFormat, list[str]]:
    """由開頭的內容推測格式；已知的部分可以指定。第二個值說明需要確認的推測。"""
    notes: list[str] = []
    if encoding is None:
        encoding, notes = _guess_encoding(data)
    text = _decode(data, TextFormat(encoding).encoding)
    head = list(itertools.islice(io.StringIO(text, newline=""), _SAMPLE_LINES))
    best: tuple[tuple[float, float], TextFormat, list[tuple[int, list[str]]]] | None = None
    for d in DELIMITERS if delimiter is None else (delimiter,):
        for point in (".", ",") if decimal is None else (decimal,):
            if d == point and decimal is None:
                continue
            candidate = TextFormat(encoding, d, point, None, None, 1)
            rows = _sample(head, candidate)
            score = _score(rows, point)
            if best is None or score > best[0]:  # 相同時保留先列出的，也就是較常見的寫法
                best = score, candidate, rows
    if best is None or best[0][1] == 0:
        raise ImportDataError(
            "找不到數值資料", fix="確認檔案含有數值；分隔字元或小數點較特殊時自行指定"
        )
    _, found, rows = best
    if found.decimal == "," and decimal is None:
        notes.append("小數點推測為逗號；如果逗號是千分位，先移除逗號再匯入")
    header, unit, first = _layout(rows, found)
    if header is None and rows[0][0] < first:
        notes.append(f"第 {first} 行之前的內容和資料的欄數不符，沒有當成標題")
    return TextFormat(encoding, found.delimiter, found.decimal, header, unit, first), notes


def _sample(head: list[str], format: TextFormat) -> list[tuple[int, list[str]]]:
    """開頭的若干行。逐行切開，前言中不成對的引號才不會影響後面。"""
    rows = []
    for number, line in enumerate(head, 1):
        if format.delimiter == " ":
            cells = _words(line)
        else:
            try:
                cells = next(csv.reader([line], delimiter=format.delimiter), [])
            except csv.Error:
                continue
        cells = [c.strip() for c in cells]
        if any(cells):
            rows.append((number, cells))
        if len(rows) == _SAMPLE_ROWS:
            break
    return rows


def _usable(cell: str, decimal: str) -> bool:
    return is_number(cell, decimal) or match_clock(cell) is not None


def _typical(rows: list[tuple[int, list[str]]]) -> list[list[str]]:
    """後半部中欄數最常見的行；前半部可能含有前言與標題。"""
    tail = [cells for _, cells in rows[len(rows) // 2 :]]
    if not tail:
        return []
    widths, overall = Counter(map(len, tail)), Counter(len(cells) for _, cells in rows)
    width = max(widths, key=lambda w: (widths[w], overall[w]))
    return [cells for cells in tail if len(cells) == width]


def _score(rows: list[tuple[int, list[str]]], decimal: str) -> tuple[float, float]:
    """欄數一致且可以解讀成數值的比例越高越好；只有一欄時排在最後。"""
    typical = _typical(rows)
    if not typical:
        return 0, 0
    width = len(typical[0])
    count = sum(_usable(c, decimal) for cells in typical for c in cells)
    share = count / (width * len(typical)) * len(typical) / len(rows[len(rows) // 2 :])
    return (1 if width > 1 and share > 0 else 0), share


def _layout(
    rows: list[tuple[int, list[str]]], format: TextFormat
) -> tuple[int | None, int | None, int]:
    """標題、單位與資料的行號。"""
    typical = _typical(rows)
    width = len(typical[0])
    rows = [(line, _trimmed(cells, width)) for line, cells in rows]
    counts = [sum(_usable(cells[i], format.decimal) for cells in typical) for i in range(width)]
    numeric = [i for i, n in enumerate(counts) if n >= min(len(typical) / 2, max(counts))]

    def some(cells: list[str]) -> bool:
        return len(cells) == width and any(_usable(cells[i], format.decimal) for i in numeric)

    def all_numeric(cells: list[str]) -> bool:
        return some(cells) and all(
            _usable(cells[i], format.decimal) or cells[i].lower() in MISSING for i in numeric
        )

    first = next((k for k, (_, cells) in enumerate(rows) if all_numeric(cells)), None)
    if first is None:
        first = next(k for k, (_, cells) in enumerate(rows) if some(cells))
    # 開頭的資料可能有錯誤的內容；算進資料，匯入時才會指出來，不會被當成標題而略過。
    while first and some(rows[first - 1][1]):
        first -= 1

    def titles(k: int) -> list[str] | None:
        """第 ``k`` 列可以當成標題時的內容。"""
        if k < 0:
            return None
        cells = rows[k][1]
        if cells[0] in ("#", "%") and len(cells) > width:
            cells = cells[1:]  # 以空白分隔時，註解符號自成一欄
        return cells if len(cells) == width else None

    line = rows[first][0]
    above, higher = titles(first - 1), titles(first - 2)
    if above is None:
        return None, None, line
    written = [c.strip("[]()（）") for c in above if c]
    if higher and any(higher) and written and all(known_unit(c) for c in written):
        return rows[first - 2][0], rows[first - 1][0], line
    return rows[first - 1][0], None, line
