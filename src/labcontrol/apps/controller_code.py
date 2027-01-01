"""把模型中的一個子系統轉成控制板執行的 C++ 程式。

產生的程式實作 ``firmware/labcontrol/controller.h`` 的介面，計算順序和模擬引擎相同：每個取樣
時刻先依執行計畫算出全部的輸出，再更新狀態。子系統內的模組必須都在同一組取樣時刻計算；
不能轉換時一次列出全部的原因，不會產生部分的程式。
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import inf, isfinite, prod, sqrt

import numpy as np

from labcontrol.blocks.control import StateEstimator, StateFeedback
from labcontrol.blocks.discrete import DiscreteStateSpace
from labcontrol.blocks.encoder import EncoderReading
from labcontrol.blocks.transducers import SPAN_TOLERANCE
from labcontrol.core.block import Block
from labcontrol.core.errors import LabControlError
from labcontrol.core.files import replace_file
from labcontrol.core.hierarchy import SEPARATOR, Expanded, Inport, Outport, Subsystem, expand, trace
from labcontrol.core.model import Model, PortRef, Problem, Severity
from labcontrol.core.signals import Shape, SignalKind
from labcontrol.engine.compiler import Plan, Step, compile_model
from labcontrol.io.protocol import MAX_INPUTS, MAX_OUTPUTS

UNO_MEMORY = 400
"""Uno 與 Nano 可以留給控制器程式的記憶體（位元組），見 ``ControllerCode.memory``。

2048 個位元組扣除韌體本身與它的堆疊，再保留餘裕；``test_firmware.py`` 以 simavr 確認。
"""

MAX_MEMORY = 100_000
"""任何控制板的上限（位元組）。ESP32 的靜態變數最多約 160 KB，其中一部分由韌體與系統使用。"""

FILTER_TOLERANCE = 1e-3
"""濾波器與線性系統以單精度計算時可以接受的誤差，相對於最大的輸出；約是 10 位元類比讀值的一個刻度。"""

HORIZON = 100_000
"""估計線性系統的誤差時最多考慮的步數。不會衰減的系統（例如積分）的誤差隨時間增加，只估計到這裡。"""

LARGEST_COUNT = 2**24
"""單精度可以準確表示的連續整數的上限。控制器的輸入是單精度，更大的計數在送到控制板時就已經改變。"""


class ControllerCodeError(LabControlError):
    """子系統不能轉成控制器程式。``problems`` 列出每一個原因。"""

    def __init__(self, problems: Iterable[Problem]) -> None:
        self.problems = tuple(problems)
        details = "\n".join(str(p) for p in self.problems)
        super().__init__(
            f"有 {len(self.problems)} 個問題，不能產生控制器程式\n{details}",
            fix="依各項說明修正後再產生",
        )


@dataclass(frozen=True)
class ControllerPort:
    """子系統的一個埠；``offset`` 是第一個元素在 ``u`` 或 ``y`` 的位置。"""

    port: str
    label: str
    kind: SignalKind
    shape: Shape
    offset: int

    @property
    def size(self) -> int:
        return prod(self.shape)


@dataclass(frozen=True)
class ControllerCode:
    """``source`` 是 controller.cpp 的全文；``id`` 由計算的內容決定，改名不影響。

    ``memory`` 是狀態、係數與計算時的變數在控制板上最多使用的位元組數，不含韌體本身。
    """

    path: str
    name: str
    period: Fraction
    inputs: tuple[ControllerPort, ...]
    outputs: tuple[ControllerPort, ...]
    skipped: tuple[str, ...]
    id: int
    memory: int
    source: str


# 索引（C++ 的整數運算式）對應元素的運算式；純量不使用索引。
_Operand = Callable[[str], str]


def generate_controller(model: Model, path: str) -> ControllerCode:
    """``path`` 是子系統的路徑，例如 ``b3`` 或 ``b3/b2``；``model`` 不變，也不執行任何模組。"""
    node = model.find(path)
    if not isinstance(node.block, Subsystem):
        raise LabControlError(
            "不是子系統，不能產生控制器程式",
            fix="把控制器的模組選取起來建立成子系統，再指定該子系統",
            block=node.name,
        )
    # 只編譯而不執行，因此不需要使用者同意自訂程式碼；同意只留在複本。
    model = model.copy()
    model.approve_code(model.pending_code)
    plan = compile_model(model)
    tree = expand(model)
    name = tree.nodes[path].name
    prefix = path + SEPARATOR
    steps = [step for step in plan.steps if step.block_id.startswith(prefix)]

    problems, period, skipped = _check_steps(plan, steps)
    inputs = _ports(tree, plan, path, Inport)
    outputs = _ports(tree, plan, path, Outport)

    def report(reason: str, fix: str) -> None:
        error = LabControlError(reason, fix=fix, block=name)
        problems.append(Problem(Severity.ERROR, path, error))

    if period is None and not problems:
        report("沒有任何在取樣時刻計算的模組，無法決定取樣週期", "在輸入加入零階保持")
    if not outputs:
        report("沒有輸出", "在子系統內加入子系統輸出")
    for what, ports, limit in (("輸入", inputs, MAX_INPUTS), ("輸出", outputs, MAX_OUTPUTS)):
        if (count := sum(port.size for port in ports)) > limit:
            report(
                f"{what}共有 {count} 個數值，和控制板通訊時一次最多 {limit} 個",
                "減少訊號的個數或長度",
            )
    for port in outputs:
        if _entry(tree, path, PortRef(prefix + port.port, "u"))[0]:
            report(
                f"輸出「{port.label}」直接接到子系統的輸入，沒有取樣",
                "在兩者之間加入零階保持；不需要計算的訊號也可以改在子系統外連接",
            )
    if problems:
        raise ControllerCodeError(problems)
    assert period is not None

    writer = _Writer(plan, tree, path, inputs)
    for number, step in enumerate(steps):
        if step.block.output_ports:
            try:
                writer.add(number, step)
            except LabControlError as error:
                problems.append(Problem(Severity.ERROR, step.block_id, error))
    if problems:
        raise ControllerCodeError(problems)
    code = writer.finish(outputs)
    if (memory := _memory(code)) > MAX_MEMORY:
        largest = max(writer.memory, key=lambda block: writer.memory[block])
        error = LabControlError(
            f"控制器需要 {memory:,} 個位元組的記憶體，超過控制板的上限 {MAX_MEMORY:,} 個；"
            f"這個模組使用 {writer.memory[largest]:,} 個，是最多的",
            fix="減少筆數、係數的個數或向量的長度；低通等濾波可以改用濾波器模組，需要的記憶體較少",
            block=tree.nodes[largest].name,
        )
        raise ControllerCodeError([Problem(Severity.ERROR, largest, error)])
    # 註解含有名稱，不影響計算；其餘任何改變都會得到不同的識別碼。
    essence = re.sub(r"\s*//.*", "", code) + f"\nperiod {period}"
    number = int.from_bytes(hashlib.sha256(essence.encode()).digest()[:4], "big")
    # 模組名稱只有一行可以顯示的文字，而且後面固定接著引號，因此不會變成程式。
    head = _header(name, period, inputs, outputs, number)
    return ControllerCode(
        path,
        name,
        period,
        inputs,
        outputs,
        tuple(skipped),
        number,
        memory,
        f"{head}\n{code}",
    )


def save_controller(path: str | os.PathLike[str], code: ControllerCode) -> None:
    """寫入 controller.cpp；失敗時原有的檔案不變。"""
    try:
        replace_file(path, code.source.encode("utf-8"))
    except OSError as error:
        raise LabControlError(
            f"無法寫入「{path}」：{error.strerror or error}", fix="改用可以寫入的位置"
        ) from error


def _memory(code: str) -> int:
    """全部變數的大小。暫時的變數視為同時存在，因此是上限；AVR 的常數也會占用記憶體。"""
    pattern = r"\b(Real|bool|uint8_t|uint16_t) \w+(?:\[(\d+)\])?(?: =|;)"
    text = re.sub(r"//.*", "", code)
    sizes = {"Real": 4, "uint16_t": 2}
    return sum(sizes.get(kind, 1) * int(size or 1) for kind, size in re.findall(pattern, text))


# --- 檢查 ---


def _check_steps(
    plan: Plan, steps: Sequence[Step]
) -> tuple[list[Problem], Fraction | None, list[str]]:
    """回傳問題、共同的取樣週期，以及只記錄或接收訊號、不需要轉換的模組。"""
    problems: list[Problem] = []
    skipped: list[str] = []
    first: Step | None = None
    producer = {signal: step for step in steps for signal in step.outputs}
    steady: set[str] = set()  # 只由常值算出的模組；引擎視為連續，但它的值不會改變

    for step in steps:
        block, time = step.block, step.sample_time

        def report(reason: str, fix: str, step: Step = step) -> None:
            error = LabControlError(reason, fix=fix, block=step.block.name)
            problems.append(Problem(Severity.ERROR, step.block_id, error))

        if block.spec.type_id in _IGNORED:
            skipped.append(block.name)
            continue
        if block.spec.type_id not in _EMITTERS:
            report(
                f"「{block.spec.label}」不能在控制板上執行",
                "移到子系統外，或改用離散的模組，例如以離散轉移函數或離散執行的 PID 代替連續的模組",
            )
            continue
        if time.mode == "constant" or (
            block.sample_time.mode == "inherited"
            and all(x is None or x in producer for x in step.sources)
            and all(producer[x].block_id in steady for x in step.sources if x is not None)
        ):
            steady.add(step.block_id)
        elif time.period is None:
            if block.sample_time.mode == "inherited":
                report(
                    "跟隨連續的訊號計算，但控制板只在取樣時刻計算",
                    "在子系統的每個輸入之後加入零階保持",
                )
            else:
                report("以連續方式執行，但控制板只在取樣時刻計算", "執行方式改成離散")
        elif time.offset:
            report(f"取樣偏移是 {time.offset} 秒", "取樣偏移改成 0")
        elif first is None:
            first = step
        elif time.period != first.sample_time.period:
            report(
                f"取樣週期是 {time.period} 秒，和模組「{first.block.name}」的"
                f" {first.sample_time.period} 秒不同",
                "子系統內使用相同的取樣週期",
            )
    return problems, None if first is None else first.sample_time.period, skipped


def _ports(tree: Expanded, plan: Plan, path: str, cls: type[Block]) -> tuple[ControllerPort, ...]:
    block = tree.nodes[path].block
    shapes = {signal.ref: signal.shape for signal in plan.signals}
    found = []
    offset = 0
    for port in block.input_ports if cls is Inport else block.output_ports:
        target = (
            PortRef(path, port.name)
            if cls is Inport
            else PortRef(f"{path}{SEPARATOR}{port.name}", "u")
        )
        source = trace(tree, target)
        assert source is not None  # 模型已通過檢查，每個埠都有接上
        found.append(ControllerPort(port.name, port.label, port.kind, shapes[source], offset))
        offset += found[-1].size
    return tuple(found)


def _entry(tree: Expanded, path: str, target: PortRef) -> tuple[bool, PortRef]:
    """內層的輸入 ``target`` 由哪裡取得訊號：（True，子系統的輸入埠）或（False，內層的輸出）。"""
    ports = {PortRef(path, port.name) for port in tree.nodes[path].block.input_ports}
    source = trace(tree, target, stop=ports)
    assert source is not None
    return source in ports, source


# --- 產生程式 ---


def _real(value: float) -> str:
    """單精度可以表示的常數。"""
    value = float(value)
    with np.errstate(all="ignore"):
        single = float(np.float32(value))
    if not isfinite(single) or (value and not single):
        raise LabControlError(
            f"參數或係數 {value:g} 超出單精度浮點數的範圍，控制板無法表示",
            fix="調整單位或係數，讓絕對值大約在 1e-38 到 3e38 之間",
        )
    return f"Real({value!r})"


def _literal(value: object, kind: SignalKind) -> str:
    if kind is SignalKind.BOOLEAN:
        return "true" if value else "false"
    return _real(value)  # type: ignore[arg-type]


def _header(
    name: str,
    period: Fraction,
    inputs: Sequence[ControllerPort],
    outputs: Sequence[ControllerPort],
    number: int,
) -> str:
    lines = [
        "// 由 LabControl 產生，請修改模型後重新產生，不要直接修改這個檔案。",
        "// 尚未實機驗證。用來控制會動作的設備之前，須由人員檢查。",
        f"// 控制器：「{name}」",
        f"// 取樣週期：{period} 秒",
    ]
    for what, symbol, ports in (("輸入", "u", inputs), ("輸出", "y", outputs)):
        for port in ports:
            last = port.offset + port.size - 1
            place = f"{port.offset}" if port.size == 1 else f"{port.offset} 到 {last}"
            lines.append(f"// {what} {symbol}[{place}]：「{port.label}」")
    count = [sum(port.size for port in ports) for ports in (inputs, outputs)]
    lines += [
        '#include "controller.h"',
        "",
        "#include <math.h>",
        "",
        "namespace labcontrol {",
        "namespace controller {",
        "",
        f"const uint32_t kId = 0x{number:08x}UL;",
        f"const uint8_t kInputs = {count[0]};",
        f"const uint8_t kOutputs = {count[1]};",
        "",
    ]
    return "\n".join(lines)


class _Writer:
    """依執行順序收集各模組的程式。各區段分開，才能先算完全部的輸出再更新狀態。"""

    def __init__(
        self, plan: Plan, tree: Expanded, path: str, inputs: Sequence[ControllerPort]
    ) -> None:
        self._plan, self._tree, self._path = plan, tree, path
        self._inputs = {port.port: port for port in inputs}
        self._position = {signal.ref: i for i, signal in enumerate(plan.signals)}
        self.helpers: set[str] = set()
        self.data: list[str] = []
        self.reset: list[str] = []
        self.output: list[str] = []
        self.update: list[str] = []
        self.memory: dict[str, int] = {}  # 各模組使用的位元組數

    def add(self, number: int, step: Step) -> None:
        title = f"  // 「{step.block.name}」"
        sections = (self.data, self.reset, self.output, self.update)
        before = [len(section) for section in sections]
        try:
            _EMITTERS[step.block.spec.type_id](_Emitter(self, number, step))
        except LabControlError as error:
            error.block = step.block.name
            raise
        added = [line for s, start in zip(sections, before, strict=True) for line in s[start:]]
        self.memory[step.block_id] = _memory("\n".join(added))
        for section, start in zip(sections, before, strict=True):
            if len(section) > start:
                section.insert(start, title if section is not self.data else title.strip())

    def shape(self, index: int) -> Shape:
        return self._plan.signals[index].shape

    def signal(self, index: int) -> _Operand:
        return _named(f"s{index}", self.shape(index))

    def operand(self, target: PortRef) -> _Operand:
        outside, source = _entry(self._tree, self._path, target)
        if not outside:
            return self.signal(self._position[source])
        port = self._inputs[source.port]

        def element(i: str) -> str:
            where = f"{port.offset}" if port.shape == () else _plus(port.offset, i)
            text = f"u[{where}]"
            return f"({text} != 0)" if port.kind is SignalKind.BOOLEAN else text

        return element

    def finish(self, outputs: Sequence[ControllerPort]) -> str:
        results = []
        for port in outputs:
            value = self.operand(PortRef(f"{self._path}{SEPARATOR}{port.port}", "u"))
            for i in range(port.size):
                text = value(str(i))
                if port.kind is SignalKind.BOOLEAN:
                    text = f"{text} ? Real(1) : Real(0)"
                results.append(f"  y[{port.offset + i}] = {text};")
        body = [*self.output, *results, *self.update]
        # 沒有使用的訊號（例如接到終端）明確標示，編譯時才不會出現警告。
        text = re.sub(r"//.*", "", "\n".join(body))
        declared = set(re.findall(r"\b(?:Real|bool) (s\d+)\b", text))
        # 去除宣告與指定值的部分，剩下的才是讀取。
        text = re.sub(r"\b(?:Real|bool) s\d+\b|\bs\d+\[\w+\] = ", "", text)
        words = set(re.findall(r"\b(?:s\d+|u)\b", text))
        unused = sorted(declared - words)
        unused += [] if "u" in words else ["u"]
        lines = [_HELPERS[name] for name in _HELPERS if name in self.helpers]
        lines += [*self.data, "", "void reset() {", *self.reset, "}", ""]
        lines += ["void step(const Real *u, Real *y) {", *self.output, *results, *self.update]
        lines += [f"  (void){name};" for name in unused]
        lines += ["}", "", "}  // namespace controller", "}  // namespace labcontrol", ""]
        return "\n".join(lines)


def _plus(offset: int, i: str) -> str:
    if i.isdecimal():
        return str(offset + int(i))
    return f"{offset} + {i}" if offset else i


def _named(name: str, shape: Shape) -> _Operand:
    return lambda i: name if shape == () else f"{name}[{i}]"


class _Emitter:
    """產生一個模組的程式。``u`` 是各輸入，沒有連接的埠是預設值。"""

    def __init__(self, writer: _Writer, number: int, step: Step) -> None:
        self._writer, self._number, self._step = writer, number, step
        self.block, self.params = step.block, step.block.params
        self.shapes = step.input_shapes
        self.u = [
            self._input(i, port.name, port.kind) for i, port in enumerate(step.block.input_ports)
        ]

    def _input(self, i: int, port: str, kind: SignalKind | None) -> _Operand:
        if self._step.sources[i] is not None:
            return self._writer.operand(PortRef(self._step.block_id, port))
        assert kind is not None
        return self.constant(self._step.defaults[i], kind, f"d{i}")

    # --- 名稱與資料 ---

    def constant(
        self, value: object, kind: SignalKind = SignalKind.NUMBER, tag: str = "c"
    ) -> _Operand:
        """各元素相同時直接寫出數值，否則使用常數陣列。"""
        array = np.asarray(value)
        items = [_literal(x, kind) for x in array.ravel().tolist()]
        if len(set(items)) == 1:
            return lambda i: items[0]
        name = f"{tag}{self._number}"
        ctype = _ctype(kind)
        self._writer.data.append(
            f"static const {ctype} {name}[{len(items)}] = {{{', '.join(items)}}};"
        )
        return _named(name, array.shape)

    def state(self, tag: str, size: int, initial: _Operand, ctype: str = "Real") -> str:
        name = f"{tag}{self._number}"
        self._writer.data.append(f"static {ctype} {name}[{size}];")
        self._writer.reset += _loop(size, lambda i: f"{name}[{i}] = {initial(i)};")
        return name

    def variable(self, tag: str, initial: str, ctype: str = "Real") -> str:
        name = f"{tag}{self._number}"
        self._writer.data.append(f"static {ctype} {name};")
        self._writer.reset.append(f"  {name} = {initial};")
        return name

    def local(self, tag: str) -> str:
        return f"{tag}{self._number}"

    def size(self, output: int = 0) -> int:
        return prod(self._shape(output))

    def _shape(self, output: int) -> Shape:
        return self._writer.shape(self._step.outputs[output])

    # --- 敘述 ---

    def set(self, value: _Operand, output: int = 0) -> None:
        """逐元素指定一個輸出。"""
        index, shape = self._step.outputs[output], self._shape(output)
        ctype = _ctype(self.block.output_ports[output].kind)
        target = self._writer.signal(index)
        if shape == ():
            self.compute(f"const {ctype} s{index} = {value('0')};")
            return
        self.compute(f"{ctype} s{index}[{prod(shape)}];")
        self._writer.output += _loop(prod(shape), lambda i: f"{target(i)} = {value(i)};")

    def fill(self, items: Sequence[str]) -> None:
        """逐一列出唯一的輸出（向量）的各元素。"""
        ctype = _ctype(self.block.output_ports[0].kind)
        self.compute(
            f"const {ctype} s{self._step.outputs[0]}[{len(items)}] = {{{', '.join(items)}}};"
        )

    def compute_each(self, size: int, line: Callable[[str], str]) -> None:
        self._writer.output += _loop(size, line)

    def compute(self, *lines: str) -> None:
        self._writer.output += [f"  {line}" for line in lines]

    def update(self, *lines: str) -> None:
        self._writer.update += [f"  {line}" for line in lines]

    def update_each(self, size: int, line: Callable[[str], str]) -> None:
        self._writer.update += _loop(size, line)

    def helper(self, name: str) -> str:
        self._writer.helpers.add(name)
        return name


def _ctype(kind: SignalKind | None) -> str:
    return "bool" if kind is SignalKind.BOOLEAN else "Real"


def _loop(size: int, line: Callable[[str], str]) -> list[str]:
    if size == 1:
        return [f"  {line('0')}"]
    return [f"  for (int i = 0; i < {size}; ++i) {line('i')}"]


# 和 NumPy 相同：任一輸入是 NaN 時結果是 NaN，餘數的正負號跟隨除數。
_HELPERS = {
    "larger": "static inline Real larger(Real a, Real b) { return (a > b || a != a) ? a : b; }",
    "smaller": "static inline Real smaller(Real a, Real b) { return (a < b || a != a) ? a : b; }",
    "signOf": (
        "static inline Real signOf(Real x) "
        "{ return x > 0 ? Real(1) : x < 0 ? Real(-1) : x == 0 ? Real(0) : x; }"
    ),
    "roundAway": (
        "static inline Real roundAway(Real x) {\n"
        "  const Real whole = trunc(x);\n"
        "  return fabs(x - whole) >= Real(0.5) ? whole + (x < 0 ? Real(-1) : Real(1)) : whole;\n"
        "}"
    ),
    "modulo": (
        "static inline Real modulo(Real a, Real b) {\n"
        "  const Real r = fmod(a, b);\n"
        "  return (r != 0 && (r < 0) != (b < 0)) ? r + b : r;\n"
        "}"
    ),
    # 累加很多很小的變化量時，把捨去的部分留到下一次，否則單精度會漏掉它們。
    "accumulate": (
        "static void accumulate(Real &x, Real &rest, Real change) {\n"
        "  change += rest;\n"
        "  const Real sum = x + change;\n"
        "  rest = change - (sum - x);\n"
        "  x = sum;\n"
        "}"
    ),
    # 一個二階區段。x 的前兩個值是區段的輸入，之後兩個是輸出，各是（和前一筆的差，目前的值）；
    # du 與 u 是輸入在前一筆的這兩個值，結束時換成輸出的，供下一個區段使用。
    "section": (
        "static void section(Real *x, Real &du, Real &u, Real b0, Real b2, Real b, Real a2, Real a) {\n"
        "  const Real d = b0 * x[0] - b2 * du + a2 * x[2] + (b * u - a * x[3]);\n"
        "  du = x[2];\n"
        "  u = x[3];\n"
        "  x[2] = d;\n"
        "  x[3] = u + d;\n"
        "}"
    ),
}


# --- 各種模組 ---


def _constant(e: _Emitter) -> None:
    e.set(e.constant(e.params["value"]))


def _sum(e: _Emitter) -> None:
    signs = e.params["signs"]

    def value(i: str) -> str:
        first = "" if signs[0] == "+" else "-"
        rest = (f" {sign} {u(i)}" for sign, u in zip(signs[1:], e.u[1:], strict=True))
        return first + e.u[0](i) + "".join(rest)

    e.set(value)


def _product(e: _Emitter) -> None:
    operations = e.params["operations"]

    def value(i: str) -> str:
        first = "" if operations[0] == "*" else "Real(1) / "
        rest = (f" {sign} {u(i)}" for sign, u in zip(operations[1:], e.u[1:], strict=True))
        return first + e.u[0](i) + "".join(rest)

    e.set(value)


def _gain(e: _Emitter) -> None:
    gain = e.constant(e.params["gain"])
    e.set(lambda i: f"{gain(i)} * {e.u[0](i)}")


def _nested(name: str, items: Sequence[str]) -> str:
    text = items[0]
    for item in items[1:]:
        text = f"{name}({text}, {item})"
    return text


def _minmax(e: _Emitter) -> None:
    name = e.helper("larger" if e.params["function"] == "max" else "smaller")
    e.set(lambda i: _nested(name, [u(i) for u in e.u]))


_FUNCTIONS: Mapping[str, str] = {
    "square": "{0} * {0}",
    "signed_sqrt": "signOf({0}) * sqrt(fabs({0}))",
    "mod": "modulo({0}, {1})",
    "sign": "signOf({0})",
    "round": "roundAway({0})",
    **{
        name: f"{name}({{0}})"
        for name in ("sqrt", "exp", "log", "log10", "sin", "cos", "tan", "asin", "acos", "atan")
    },
    **{name: f"{name}({{0}})" for name in ("sinh", "cosh", "tanh", "floor", "ceil")},
    **{name: f"{name}({{0}}, {{1}})" for name in ("pow", "atan2", "hypot")},
}


def _function(e: _Emitter) -> None:
    pattern = _FUNCTIONS[e.params["function"]]
    for name in _HELPERS:
        if f"{name}(" in pattern:
            e.helper(name)
    e.set(lambda i: pattern.format(*(u(i) for u in e.u)))


_PLANE = ("{0} * {cos} - {1} * {sin}", "{0} * {sin} + {1} * {cos}")
_ROOT3 = _real(sqrt(3))


def _transform(e: _Emitter, fixed: Sequence[str], values: Sequence[str], turn: int = 1) -> None:
    """先算 ``fixed`` 的各個算式，``values`` 再以它們與 {cos}、{sin} 計算輸出。最後一個輸入是角度。"""
    multiple, size = e.constant(e.params["multiple"] * turn), e.size()
    lines = {"cos": "cos({m} * {angle})", "sin": "sin({m} * {angle})"}
    parts = ("partA", "partB", "partC")[: len(fixed)]
    lines |= dict(zip(parts, fixed, strict=True))
    for name, text in lines.items():
        e.compute(f"Real {e.local(name)}[{size}];")
        e.compute_each(
            size,
            lambda i, name=name, text=text: (
                f"{e.local(name)}[{i}] = "
                + text.format(*(u(i) for u in e.u), m=multiple(i), angle=e.u[-1](i))
                + ";"
            ),
        )
    for output, text in enumerate(values):
        e.set(
            lambda i, text=text: text.format(
                *(f"{e.local(part)}[{i}]" for part in parts),
                cos=f"{e.local('cos')}[{i}]",
                sin=f"{e.local('sin')}[{i}]",
            ),
            output,
        )


def _rotation(e: _Emitter) -> None:
    turn = 1 if e.params["direction"] == "to_fixed" else -1
    _transform(e, ("{0}", "{1}"), _PLANE, turn)


def _abc_to_dq(e: _Emitter) -> None:
    alpha, beta = "(Real(2) * {0} - {1} - {2}) / Real(3)", f"({{1}} - {{2}}) / {_ROOT3}"
    zero = "({0} + {1} + {2}) / Real(3)"
    _transform(e, (alpha, beta, zero), (*_PLANE, "{2}"), -1)


def _dq_to_abc(e: _Emitter) -> None:
    alpha, beta = (f"({text})" for text in _PLANE)
    side = f"{_ROOT3} / Real(2) * {beta}"
    middle = f"{{2}} - {alpha} / Real(2)"
    _transform(
        e, ("{0}", "{1}", "{2}"), (f"{alpha} + {{2}}", f"{middle} + {side}", f"{middle} - {side}")
    )


def _compare(e: _Emitter) -> None:
    e.set(lambda i: f"{e.u[0](i)} {e.params['operator']} {e.u[1](i)}")


def _logic(e: _Emitter) -> None:
    operator = e.params["operator"]
    sign = {"and": "&&", "nand": "&&", "not": "&&", "or": "||", "nor": "||"}.get(operator, "!=")
    invert = operator in ("nand", "nor", "xnor", "not")

    def value(i: str) -> str:
        text = e.u[0](i)
        for u in e.u[1:]:
            text = f"({text} {sign} {u(i)})"
        return f"!{text}" if invert else text

    e.set(value)


def _switch(e: _Emitter) -> None:
    e.set(lambda i: f"{e.u[0](i)} ? {e.u[1](i)} : {e.u[2](i)}")


def _merge(e: _Emitter) -> None:
    items = [u(str(i)) for u, shape in zip(e.u, e.shapes, strict=True) for i in range(prod(shape))]
    e.fill(items)


def _split(e: _Emitter) -> None:
    start = 0
    for output in range(len(e.block.output_ports)):
        offset = start
        e.set(lambda i, offset=offset: e.u[0](_plus(offset, i)), output)
        start += e.size(output)


def _unit_delay(e: _Emitter) -> None:
    kind = SignalKind(e.params["kind"])
    x = e.state("x", e.size(), e.constant(e.params["initial_value"], kind), _ctype(kind))
    e.set(lambda i: f"{x}[{i}]")
    e.update_each(e.size(), lambda i: f"{x}[{i}] = {e.u[0](i)};")


def _hold(e: _Emitter) -> None:
    e.set(e.u[0])


def _combine(coefficients: Iterable[float], names: Sequence[str]) -> str:
    """係數與變數的乘積和，省略係數為 0 的項。"""
    terms = []
    for coefficient, name in zip(coefficients, names, strict=True):
        if coefficient:
            terms.append(name if coefficient == 1 else f"{_real(coefficient)} * {name}")
    return " + ".join(terms) or "Real(0)"


def _transfer_function(e: _Emitter) -> None:
    a, b, c, d = e.block.matrices  # type: ignore[attr-defined]
    order = len(a)
    u = e.u[0]("0")
    state = e.local("x")
    x = [f"{state}[{i}]" for i in range(order)]
    e.set(lambda i: _combine([*c[0], d[0, 0]], [*x, u]))
    if order:
        e.state("x", order, lambda i: "Real(0)")
        new = e.local("n")
        # 先算完全部的新值，才能覆寫目前的狀態。
        rows = ", ".join(_combine([*a[i], b[i, 0]], [*x, u]) for i in range(order))
        e.update(f"const Real {new}[{order}] = {{{rows}}};")
        e.update_each(order, lambda i: f"{state}[{i}] = {new}[{i}];")


def _linear_error(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, change: np.ndarray
) -> float:
    """``_linear_system`` 以單精度計算時的誤差上限，相對於輸入在任意範圍內變動時可能的最大輸出。

    脈衝響應的絕對值總和是輸入不超過 1 時狀態與輸出的最大值。每次計算的捨入誤差不超過各項絕對值的和
    乘上運算次數，再乘上它到輸出的影響的總和；忽略捨入誤差的二次項。每個輸入分別計算，取最大的比例。
    """
    # 發散的系統改為比較除以 grow^k 之後的誤差與輸出；兩者以相同的速度增加。
    grow = max(1.0, float(np.abs(np.linalg.eigvals(a)).max()))
    a, b, change = a / grow, b / grow, change / grow
    size = 256
    # 發散到超出單精度的範圍（約 e^88）之後不必考慮。
    steps = HORIZON if grow == 1 else min(HORIZON, 88 / np.log(grow))
    state, seen = [b], [c]  # A^k B 與 C A^k
    with np.errstate(all="ignore"):
        for _ in range(size - 1):
            state.append(a @ state[-1])
            seen.append(seen[-1] @ a)
        ahead = np.linalg.matrix_power(a, size)
        x, y = np.array(state), np.array(seen)
        totals = [np.zeros_like(b), np.zeros_like(c), np.zeros_like(d)]
        for _ in range(int(np.ceil(steps / size))):
            added = [np.abs(v).sum(axis=0) for v in (x, y, c @ x)]
            totals = [total + v for total, v in zip(totals, added, strict=True)]
            if all(np.all(v <= 1e-9 * total) for v, total in zip(added, totals, strict=True)):
                break
            x, y = ahead @ x, y @ ahead
        peak, spread, largest = totals
        largest = largest + np.abs(d)
        # 每一項有係數、狀態與乘法的捨入，加上各次加法，以及累加時的 3 次。
        count = np.count_nonzero(np.hstack((change, b)), axis=1)[:, None] + 5
        noise = spread @ (count * (np.abs(change) @ peak + np.abs(b)))
        terms = np.abs(c) @ peak + np.abs(d)
        noise += (np.count_nonzero(np.hstack((c, d)), axis=1)[:, None] + 2) * terms
        acts = largest > 1e-12 * terms  # 其餘是輸入對輸出沒有作用，只剩雙精度的捨入
        return 2.0**-24 * float(np.max(noise[acts] / largest[acts], initial=0.0))


def _linear_system(
    e: _Emitter, matrices: tuple[np.ndarray, ...], initial: np.ndarray, inputs: Sequence[str]
) -> None:
    """x[k+1] = A x + B u，y = C x + D u。

    取樣很快時 A 接近單位矩陣，逐項相乘再相加會漏掉很小的變化；對角線接近 1 的狀態改為累加變化量
    (A - I) x + B u，並補償捨去的部分。係數直接寫在算式中，不占用記憶體。
    """
    a, b, c, d = matrices
    order = len(a)
    gradual = (a.diagonal() > 0.5) & (a.diagonal() < 2)
    change = a - np.diag(gradual.astype(float))
    error = _linear_error(a, b, c, d, change)
    if not error <= FILTER_TOLERANCE:
        raise LabControlError(
            f"控制板以單精度計算時，誤差可能達到輸出的 {error:.2g} 倍，超過 {FILTER_TOLERANCE:g} 倍："
            "計算時有接近的大數相減，通常是取樣週期相對於系統的反應太短，或階數太高",
            fix="加長取樣週期、把高階的系統拆成數個低階的串接，或把這個模組移到子系統外；"
            "低通等濾波改用濾波器模組",
        )
    x = e.state("x", order, e.constant(initial, tag="start"))
    names = [*(f"{x}[{i}]" for i in range(order)), *inputs]
    items = [_combine(row, names) for row in np.hstack((c, d))]
    if len(items) == 1:
        e.set(lambda i: items[0])
    else:
        e.fill(items)
    new = e.local("n")
    rows = ", ".join(_combine(row, names) for row in np.hstack((change, b)))
    # 先算完全部的新值，才能覆寫目前的狀態。
    e.update(f"const Real {new}[{order}] = {{{rows}}};")
    if gradual.any():
        rest = e.state("rest", int(gradual.sum()), lambda i: "Real(0)")
    for i in range(order):
        if gradual[i]:
            place = int(gradual[:i].sum())
            e.update(f"{e.helper('accumulate')}({x}[{i}], {rest}[{place}], {new}[{i}]);")
        else:
            e.update(f"{x}[{i}] = {new}[{i}];")


def _elements(e: _Emitter, port: int) -> list[str]:
    """一個輸入（純量或向量）的全部元素。"""
    return [e.u[port](str(i)) for i in range(prod(e.shapes[port]))]


def _state_space(e: _Emitter) -> None:
    block: DiscreteStateSpace = e.block  # type: ignore[assignment]
    _linear_system(e, block.matrices, block.initial_state, _elements(e, 0))


def _state_estimator(e: _Emitter) -> None:
    block: StateEstimator = e.block  # type: ignore[assignment]
    inputs = [*_elements(e, 0), *_elements(e, 1)]
    _linear_system(e, block.matrices, block.initial_state, inputs)


def _state_feedback(e: _Emitter) -> None:
    """和 ``blocks/control.py`` 的離散執行相同；誤差的積分補償捨去的部分。"""
    block: StateFeedback = e.block  # type: ignore[assignment]
    (gain, follow), (lower, upper) = block.gains, block.limits
    outputs, commands = follow.shape
    integral = e.params["command"] == "integral"
    if integral:
        x = e.state("x", commands, e.constant(block.initial_integral, tag="start"))
        rest = e.state("rest", commands, lambda i: "Real(0)")
        command = [f"{x}[{j}]" for j in range(commands)]
    else:
        command = [e.u[1]("0" if e.shapes[1] == () else str(j)) for j in range(commands)]
    names = [*_elements(e, 0), *command]
    raw = [f"{e.local('raw')}[{i}]" for i in range(outputs)]
    rows = ", ".join(_combine(row, names) for row in np.hstack((-gain, follow)))
    e.compute(f"const Real {e.local('raw')}[{outputs}] = {{{rows}}};")

    def clip(i: int) -> str:
        text = raw[i]
        if isfinite(lower[i]):
            text = f"{raw[i]} < {_real(lower[i])} ? {_real(lower[i])} : {text}"
        if isfinite(upper[i]):
            text = f"{raw[i]} > {_real(upper[i])} ? {_real(upper[i])} : {text}"
        return text

    if outputs == 1:
        e.set(lambda i: clip(0))
    else:
        e.fill([clip(i) for i in range(outputs)])
    if not integral:
        return
    for j in range(commands):
        error = f"{e.local('error')}_{j}"
        r, y = (e.u[port]("0" if e.shapes[port] == () else str(j)) for port in (1, 2))
        e.update(f"const Real {error} = {r} - {y};")
        # 誤差是正或負時，會把哪些已到上下限的輸出推得更遠。
        stops: dict[str, list[str]] = {">": [], "<": []}
        for i in range(outputs):
            if not follow[i, j]:
                continue
            up, down = (">", "<") if follow[i, j] > 0 else ("<", ">")
            if isfinite(upper[i]):
                stops[up].append(f"{raw[i]} >= {_real(upper[i])}")
            if isfinite(lower[i]):
                stops[down].append(f"{raw[i]} <= {_real(lower[i])}")
        frozen = " || ".join(
            f"({error} {sign} 0 && ({' || '.join(tests)}))"
            for sign, tests in stops.items()
            if tests
        )
        change = f"{_real(e.params['period'])} * {error}"
        add = f"{e.helper('accumulate')}({x}[{j}], {rest}[{j}], {change});"
        e.update(f"if (!({frozen})) {add}" if frozen else add)


def _saturation(e: _Emitter) -> None:
    limit = e.params["limit"]

    def value(i: str) -> str:
        text = e.u[0](i)
        if limit != "upper":
            text = f"{e.helper('larger')}({text}, {_real(e.params['lower'])})"
        if limit != "lower":
            text = f"{e.helper('smaller')}({text}, {_real(e.params['upper'])})"
        return text

    e.set(value)


def _dead_zone(e: _Emitter) -> None:
    lower, upper = _real(e.params["lower"]), _real(e.params["upper"])
    larger, smaller = e.helper("larger"), e.helper("smaller")
    e.set(lambda i: f"{e.u[0](i)} - {smaller}({larger}({e.u[0](i)}, {lower}), {upper})")


def _analog_scaling(e: _Emitter) -> None:
    p, kind = e.params, e.params["signal"]
    start, end = p[f"{kind}_low"], p[f"{kind}_high"]
    below, above = -p["under"], 1.0 + p["over"]
    place = e.local("p")
    e.compute(f"const Real {place} = ({e.u[0]('0')} - {_real(start)}) / {_real(end - start)};")
    clipped = (
        f"{e.helper('smaller')}({e.helper('larger')}({place}, {_real(below)}), {_real(above)})"
    )
    e.set(lambda i: f"{_real(p['low'])} + {clipped} * {_real(p['high'] - p['low'])}")
    low, high = _real(below - SPAN_TOLERANCE), _real(above + SPAN_TOLERANCE)
    e.set(lambda i: f"{place} < {low} || {place} > {high}", 1)


def _encoder_reading(e: _Emitter) -> None:
    """和 ``blocks/encoder.py`` 相同，但保存每次取樣的移動量，而不是展開後的計數。

    展開後的計數會一直增加，超過單精度的範圍後，相減得到的轉速不正確；移動量一直是很小的整數。
    """
    block: EncoderReading = e.block  # type: ignore[assignment]
    fix = (
        "使用 16 位元的計數器，這個模組與計數的來源填相同的範圍；計數器不能改變時，"
        "在子系統外以「數學函數」取 65536 的餘數，這個模組選沒有負數的整數、16 位元"
    )
    step, modulus, time = block.factors
    if not modulus:
        raise LabControlError(
            "計數沒有限制範圍，控制板以單精度接收計數，"
            f"超過 {LARGEST_COUNT:,} 之後不再準確，而且無法察覺",
            fix=fix,
        )
    if modulus > LARGEST_COUNT:
        raise LabControlError(
            f"計數的範圍是 {modulus:,.0f} 個，控制板以單精度接收計數，"
            f"超過 {LARGEST_COUNT:,} 個時不能準確表示",
            fix=fix,
        )
    count = e.u[0]("0")
    started = e.variable("started", "false", "bool")
    last = e.variable("last", "Real(0)")
    total = e.variable("total", "Real(0)")  # 展開後的計數是 total + rest
    rest = e.variable("rest", "Real(0)")
    move, now = e.local("move"), e.local("now")
    half, whole = _real(modulus / 2), _real(modulus)
    # fmod 沒有捨入誤差，因此剛好是一半時也和引擎相同：視為往正的方向。
    e.compute(
        f"Real {move} = {started} ? fmod({count} - {last}, {whole}) : Real(0);",
        f"if ({move} > {half}) {move} -= {whole};",
        f"if ({move} <= -{half}) {move} += {whole};",
        f"const Real {now} = {started} ? {total} + ({rest} + {move}) : {count};",
    )
    e.set(lambda i: f"{_real(e.params['zero'])} + {_real(step)} * {now}")
    change, kept = move, e.params["span"] - 1
    if kept:
        past = e.state("past", kept, lambda i: "Real(0)")
        change = e.local("change")
        e.compute(f"Real {change} = {move};")
        e.compute_each(kept, lambda i: f"{change} += {past}[{i}];")
        if kept > 1:
            e.update_each(kept - 1, lambda i: f"{past}[{i}] = {past}[{_plus(1, i)}];")
        e.update(f"{past}[{kept - 1}] = {move};")
    e.set(lambda i: f"{_real(step / time)} * {change}", 1)
    e.update(
        f"if ({started}) {e.helper('accumulate')}({total}, {rest}, {move});",
        f"else {total} = {count};",
        f"{last} = {count};",
        f"{started} = true;",
    )


def _hysteresis(e: _Emitter) -> None:
    p = e.params
    size = e.size()
    initial = "true" if p["initial"] == "high" else "false"
    x = e.state("x", size, lambda i: initial, "bool")
    new = e.local("n")
    lower, upper = _real(p["lower"]), _real(p["upper"])
    e.compute(f"bool {new}[{size}];")
    e.compute_each(
        size,
        lambda i: (
            f"{new}[{i}] = {e.u[0](i)} >= {upper} || ({x}[{i}] && !({e.u[0](i)} <= {lower}));"
        ),
    )
    e.set(lambda i: f"{new}[{i}] ? {_real(p['high_output'])} : {_real(p['low_output'])}")
    e.update_each(size, lambda i: f"{x}[{i}] = {new}[{i}];")


def _pid(e: _Emitter) -> None:
    """和 ``blocks/control.py`` 的離散執行相同，運算順序也相同。狀態的意義見該處。"""
    p = e.params
    setpoint, measurement, auto, manual = (u("0") for u in e.u)
    limit = p["limit"]
    lower = p["lower"] if limit in ("lower", "both") else -inf
    upper = p["upper"] if limit in ("upper", "both") else inf
    h = float(p["period"])
    on_error = p["derivative_on"] == "error"

    phase = e.variable("phase", "0", "uint8_t")  # 0 還沒開始、1 自動、2 手動
    bias = e.variable("bias", "Real(0)")
    integral = e.variable("integral", _real(p["initial_integral"]))
    names = ("error", "target", "isAuto", "wantAuto", "pd", "raw", "y", "now", "free", "rate")
    error, target, is_auto, want, pd, raw, y, now, free, rate = map(e.local, names)

    def clip(value: str) -> str:
        text = value
        if isfinite(lower):
            text = f"{value} < {_real(lower)} ? {_real(lower)} : {text}"
        if isfinite(upper):
            text = f"{value} > {_real(upper)} ? {_real(upper)} : {text}"
        return text

    e.compute(
        f"const bool {want} = {auto};",
        f"const bool {is_auto} = {phase} == 0 ? {want} : {phase} == 1;",
        f"const Real {error} = {setpoint} - {measurement};",
    )
    proportional = f"{_real(p['kp'])} * {error}"
    if p["kd"]:
        filtered = e.variable("filtered", "Real(0)")
        lag = _real(p["filter_time"] + h)
        slope = f"(({target} - {filtered}) / {lag})"
        if not on_error:  # 開始前視為量測值一直不變
            slope = f"({phase} == 0 ? Real(0) : {slope})"
        source = f"{setpoint} - {measurement}" if on_error else f"-{measurement}"
        e.compute(f"const Real {target} = {source};")
        proportional += f" + {_real(p['kd'])} * {slope}"
    e.compute(
        f"const Real {pd} = {proportional};",
        f"const Real {raw} = {is_auto} ? {pd} + {integral} : {manual} + {bias};",
        f"const Real {y} = {clip(raw)};",
    )
    e.set(lambda i: y)

    # 切換的當下仍輸出原來的值，之後才由新的方式接續。
    start = f"{y} - {manual}" if p["manual_start"] == "hold" else "Real(0)"
    e.update(
        f"Real {free} = {raw};",
        f"if ({want} != {is_auto}) {{",
        f"  if ({want}) {{",
        f"    {integral} = {y} - {pd};",
        f"    {free} = {y};",
        "  } else {",
        f"    {bias} = {start};",
        "  }",
        "}",
    )
    change = rate
    if p["anti_windup"] == "back_calculation":
        e.update(f"const Real {now} = {clip(free)};")
        change = f"({rate} + ({now} - {free}) / {_real(max(p['tracking_time'], h))})"
    stops = []
    if p["anti_windup"] == "clamping":
        if isfinite(upper):
            stops.append(f"({free} >= {_real(upper)} && {rate} > 0)")
        if isfinite(lower):
            stops.append(f"({free} <= {_real(lower)} && {rate} < 0)")
    condition = f"{want} && !({' || '.join(stops)})" if stops else want
    e.update(
        f"const Real {rate} = {_real(p['ki'])} * {error};",
        f"if ({condition}) {integral} = {integral} + {_real(h)} * {change};",
    )
    if not stops and change == rate:
        e.update(f"(void){free};")
    if p["kd"]:
        old = filtered if on_error else f"({phase} == 0 ? {target} : {filtered})"
        e.update(
            f"const Real {e.local('old')} = {old};",
            f"{filtered} = {e.local('old')} + {_real(h)} * ({target} - {e.local('old')}) / {lag};",
        )
    e.update(f"{phase} = {want} ? 1 : 2;")


def _single_precision_error(sections: np.ndarray) -> float:
    """``section`` 以單精度計算時的誤差估計，相對於最大的輸出。

    每次計算的捨入誤差視為由差值 d 或輸出加入的雜訊，再乘上它到最後輸出的倍率。和輸入同頻率的部分
    （包含固定的輸入）取各頻率中最大的，其餘視為隨機，取 3 倍標準差。
    """
    unit = 2.0**-24
    b0, b1, b2, _, a1, a2 = sections.T[:, :, None]
    b, a = b0 + b1 + b2, 1 + a1 + a2
    # 由極低的頻率到取樣頻率的一半，並在每個極點的頻率附近加密。
    poles = np.concatenate([np.roots(row[3:]) for row in sections])
    near = np.outer(
        1 - np.abs(poles), np.append(-np.geomspace(100, 0.1, 20), np.geomspace(0.1, 100, 20))
    )
    near = (np.abs(np.angle(poles))[:, None] + near).ravel()
    w = np.concatenate(
        ([0.0, np.pi], np.geomspace(1e-9, np.pi, 400), np.pi - np.geomspace(1e-9, 3, 200))
    )
    w = np.unique(np.concatenate((w, near[(near > 0) & (near < np.pi)])))
    delay = np.exp(-1j * w)
    change = 1 - delay  # 和前一筆的差
    denominator = 1 + a1 * delay + a2 * delay**2
    ahead = b0 - b2 * delay
    gain = (ahead * change + b * delay) / denominator
    value = np.cumprod(np.vstack((np.ones_like(w), np.abs(gain))), axis=0)
    step = np.abs(change)

    total = 0.0
    for k in range(len(sections)):
        terms = np.array(
            [
                np.abs(b0[k]) * step * value[k],
                np.abs(b2[k]) * step * value[k],
                np.abs(b[k]) * value[k],
                np.abs(a2[k]) * step * value[k + 1],
                np.abs(a[k]) * value[k + 1],
            ]
        )
        for same, random, y, d in (
            # 差值的每一項含有係數、乘法與加法的捨入，同時偏向一邊時以 4 次計算。
            (
                4 * terms.sum(axis=0),
                np.sqrt((terms**2).sum(axis=0)),
                1 / denominator[k],
                change / denominator[k],
            ),
            # 差值加到輸出時的捨入。
            (
                value[k + 1],
                value[k + 1],
                (1 - a2[k] * delay) / denominator[k],
                -a[k] * delay / denominator[k],
            ),
        ):
            for j in range(k + 1, len(sections)):
                y = (ahead[j] * d + b[j] * delay * y) / denominator[j]
                d = change * y
            noise = np.abs(y)
            rms = np.sqrt(np.trapezoid(noise**2, w) / np.pi)
            total += float((same * noise).max() + 3 * random.max() * rms)
    return unit * total / float(value[-1].max())


def _cascade(e: _Emitter) -> None:
    """和 ``blocks/signal_processing.py`` 的 ``_Cascade`` 相同，但改為累加每一步的差值。

    直接計算 -a1 y[k-1] - a2 y[k-2] 時是兩個接近的大數相減，單精度的誤差和（取樣率／截止頻率）²
    成正比；累加差值時只和它的一次方成正比。
    """
    sections: np.ndarray = e.block.sections  # type: ignore[attr-defined]
    if not sections[:, :3].any(axis=1).all():  # 有一個區段的輸出一直是 0
        e.set(lambda i: "Real(0)")
        return
    error = _single_precision_error(sections)
    if not error <= FILTER_TOLERANCE:
        raise LabControlError(
            f"控制板以單精度計算時，誤差可能達到輸出的 {error:.2g} 倍，超過 {FILTER_TOLERANCE:g} 倍："
            "濾波器的頻率或頻帶寬度相對於取樣率太小，或太接近取樣率的一半",
            fix="加長取樣週期（接近取樣率的一半時改為縮短）、加寬頻帶、降低階數，或把這個模組移到子系統外",
        )
    hold = e.params["initial"] == "hold"
    count, size = len(sections), e.size()
    width = 2 * count + 2  # 每個元素的狀態：濾波器的輸入與各區段的輸出，各是（差，值）
    x = e.state("x", width * size, lambda i: "Real(0)")
    p, du, u = e.local("p"), e.local("du"), e.local("u")

    def advance(k: int) -> str:
        b0, b1, b2, _, a1, a2 = sections[k]
        values = ", ".join(map(_real, (b0, b2, b0 + b1 + b2, a2, 1 + a1 + a2)))
        return f"  {e.helper('section')}({p} + {2 * k}, {du}, {u}, {values});"

    def each(*lines: str) -> list[str]:
        return [
            f"for (int i = 0; i < {size}; ++i) {{",
            f"  Real *const {p} = {x} + {width} * i;",
            *lines,
            "}",
        ]

    def enter() -> list[str]:
        new = e.u[0]("0" if e.shapes[0] == () else "i")
        return [
            f"  Real {du} = {p}[0];",
            f"  Real {u} = {p}[1];",
            f"  {p}[1] = {new};",
            f"  {p}[0] = {p}[1] - {u};",
        ]

    zeros = np.flatnonzero(sections[:, 0] == 0)
    if hold or not zeros.size:
        lines = []
        if hold:  # 視為先前一直是第一筆的值
            started = e.variable("started", "false", "bool")
            levels = np.cumprod(sections[:, :3].sum(axis=1) / sections[:, 3:].sum(axis=1))
            new = e.u[0]("0" if e.shapes[0] == () else "i")
            lines += [f"  if (!{started}) {{", f"    {p}[1] = {new};"]
            lines += [f"    {p}[{2 * k + 3}] = {_real(v)} * {p}[1];" for k, v in enumerate(levels)]
            lines += ["  }"]
        e.compute(*each(*lines, *enter(), *map(advance, range(count))))
        if hold:
            e.update(f"{started} = true;")
    else:
        # b0 是 0 的區段不需要目前的輸入，因此由最後一個這種區段開始計算輸出；前面的留到更新時。
        first = int(zeros[-1])
        begin = (f"  Real {du} = {p}[{2 * first}];", f"  Real {u} = {p}[{2 * first + 1}];")
        e.compute(*each(*begin, *map(advance, range(first, count))))
        unused = [] if first else [f"  (void){du};"]
        e.update(*each(*enter(), *map(advance, range(first)), *unused))
    e.set(
        lambda i: f"{x}[{_plus(width - 1, f'{width} * {i}')}]" if size > 1 else f"{x}[{width - 1}]"
    )


def _window(e: _Emitter, length: int) -> tuple[str, str]:
    """記住先前 ``length`` 筆輸入，由舊到新；回傳狀態與保存總和的變數的名稱。"""
    size, total = e.size(), e.local("t")
    x = e.state("x", length * size, lambda i: "Real(0)")
    e.compute(f"Real {total}[{size}];")
    if length > 1:
        kept = (length - 1) * size
        e.update_each(kept, lambda i: f"{x}[{i}] = {x}[{_plus(size, i)}];")
    e.update_each(size, lambda i: f"{x}[{_plus((length - 1) * size, i)}] = {e.u[0](i)};")
    return x, total


def _fir(e: _Emitter) -> None:
    coefficients = e.params["coefficients"]
    length, size = len(coefficients) - 1, e.size()
    now = _real(coefficients[0])
    if not length:
        e.set(lambda i: f"{now} * {e.u[0](i)}")
        return
    x, total = _window(e, length)
    if e.params["initial"] == "hold":
        started = e.variable("started", "false", "bool")
        source = e.u[0]("0" if e.shapes[0] == () else f"i % {size}")
        e.compute(f"for (int i = 0; !{started} && i < {length * size}; ++i) {x}[i] = {source};")
        e.update(f"{started} = true;")
    past = e.constant(coefficients[:0:-1])
    e.compute_each(size, lambda i: f"{total}[{i}] = Real(0);")
    e.compute(
        f"for (int k = 0; k < {length}; ++k) {{",
        f"  for (int i = 0; i < {size}; ++i) {total}[i] += {past('k')} * {x}[{size} * k + i];",
        "}",
    )
    # 第一個係數是 0 時，輸出不可讀取目前的輸入，它可能還沒計算。
    last = coefficients[0] != 0
    e.set(lambda i: f"{total}[{i}] + {now} * {e.u[0](i)}" if last else f"{total}[{i}]")


def _moving_average(e: _Emitter) -> None:
    length, size = e.params["count"] - 1, e.size()
    if not length:
        e.set(e.u[0])
        return
    x, total = _window(e, length)
    known = e.variable("known", "0", "uint16_t")
    # 每次重新加總，捨入誤差才不會累積；還沒有資料的部分是 0。
    e.compute_each(size, lambda i: f"{total}[{i}] = {e.u[0](i)};")
    e.compute(f"for (int i = 0; i < {length * size}; ++i) {total}[i % {size}] += {x}[i];")
    e.set(lambda i: f"{total}[{i}] / Real({known} + 1)")
    e.update(f"if ({known} < {length}) ++{known};")


_EMITTERS: Mapping[str, Callable[[_Emitter], None]] = {
    "labcontrol.sources.constant": _constant,
    "labcontrol.math.sum": _sum,
    "labcontrol.math.product": _product,
    "labcontrol.math.gain": _gain,
    "labcontrol.math.abs": lambda e: e.set(lambda i: f"fabs({e.u[0](i)})"),
    "labcontrol.math.minmax": _minmax,
    "labcontrol.math.function": _function,
    "labcontrol.math.rotation": _rotation,
    "labcontrol.math.abc_to_dq": _abc_to_dq,
    "labcontrol.math.dq_to_abc": _dq_to_abc,
    "labcontrol.logic.compare": _compare,
    "labcontrol.logic.logic": _logic,
    "labcontrol.logic.switch": _switch,
    "labcontrol.logic.merge": _merge,
    "labcontrol.logic.split": _split,
    "labcontrol.discrete.unit_delay": _unit_delay,
    "labcontrol.discrete.zero_order_hold": _hold,
    "labcontrol.discrete.transfer_function": _transfer_function,
    "labcontrol.discrete.state_space": _state_space,
    "labcontrol.nonlinear.saturation": _saturation,
    "labcontrol.nonlinear.dead_zone": _dead_zone,
    "labcontrol.nonlinear.hysteresis": _hysteresis,
    "labcontrol.sensors.analog_scaling": _analog_scaling,
    "labcontrol.sensors.encoder_reading": _encoder_reading,
    "labcontrol.control.pid": _pid,
    "labcontrol.control.state_feedback": _state_feedback,
    "labcontrol.control.state_estimator": _state_estimator,
    "labcontrol.signal.filter": _cascade,
    "labcontrol.signal.sections": _cascade,
    "labcontrol.signal.fir": _fir,
    "labcontrol.signal.moving_average": _moving_average,
}

# 只記錄或接收訊號，控制板不需要執行。
_IGNORED = frozenset(
    {
        "labcontrol.output.scope",
        "labcontrol.output.to_workspace",
        "labcontrol.output.terminator",
    }
)
