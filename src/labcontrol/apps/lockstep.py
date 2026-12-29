"""鎖步執行：模型中的一個子系統改由控制板計算，電腦等到結果後才前進。

每個取樣時刻，電腦先算好控制器的全部輸入，送給控制板計算一步，再以傳回的輸出計算受控體。
控制板不驅動任何腳位，因此不經過安全管理。模擬時間和實際時間無關，結果不代表即時效能。

即時模式（``Lockstep.realtime``）的計算與結果都相同，只是每個取樣時刻配合實際時間開始，並量測
週期、抖動與逾時，用來確認控制板與通訊是否來得及。模擬中沒有加入通訊的延遲。
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from labcontrol.apps.controller_code import ControllerCode, ControllerPort, generate_controller
from labcontrol.core.block import Block, BlockState, InitContext, Signals
from labcontrol.core.errors import LabControlError
from labcontrol.core.hierarchy import SEPARATOR, expand, trace
from labcontrol.core.model import Model, PortRef
from labcontrol.core.signals import SignalKind
from labcontrol.core.spec import BlockSpec, PortSpec, SampleTime
from labcontrol.engine.compiler import Plan, Step, compile_model
from labcontrol.engine.pacing import Spread
from labcontrol.engine.realtime import RealTime
from labcontrol.io.device import Device, DeviceStateError, DeviceTimeoutError
from labcontrol.io.protocol import ControllerInfo

RETRIES = 2
"""一步逾時後最多重送幾次。控制板以步數分辨重送，不會重算，因此不影響結果。"""


class BoardController(Block):
    """代替子系統的模組，計算由 ``device`` 上的控制器程式完成。

    只由 ``Lockstep`` 建立，不在模組庫中。開始模擬之前須先設定 ``device`` 並連線。
    """

    spec = BlockSpec(
        "labcontrol.apps.board_controller",
        "控制板的控制器",
        "硬體 I/O",
        "由控制板計算一個子系統",
    )

    def __init__(self, code: ControllerCode, outputs: Sequence[ControllerPort]) -> None:
        self.code = code
        self.device: Device | None = None
        self.retries = 0
        self.steps = 0
        self.clock = time.perf_counter
        self.responses = Spread()
        self._ports = tuple(outputs)
        self._size = sum(port.size for port in code.outputs)
        self._results: tuple[Any, ...] = ()
        super().__init__(code.name)

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return tuple(PortSpec(p.port, p.label, p.kind, shape=None) for p in self.code.inputs)

    def define_outputs(self) -> tuple[PortSpec, ...]:
        return tuple(PortSpec(p.port, p.label, p.kind, shape=p.shape) for p in self._ports)

    def define_sample_time(self) -> SampleTime:
        return SampleTime.discrete(self.code.period)

    def initialize(self, context: InitContext) -> BlockState:
        if self.device is None:
            raise DeviceStateError("還沒有指定執行控制器的控制板", fix="先連接控制板再開始")
        self.steps = self.retries = 0
        self.responses = Spread()
        self._check_program()
        self.device.reset_controller(self.code.id)
        return BlockState()

    def _check_program(self) -> None:
        """先說明不相符的原因；識別碼相同時，輸入與輸出的個數也相同。"""
        problem = program_problem(self.code, self.device.controller())
        if problem is not None:
            raise problem

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        number = round(t / float(self.code.period))
        # 調整參數後，引擎會重算目前的時刻；控制板已經算過這一步，不能退回。
        if number == self.steps - 1:
            return self._results
        values = [float(x) for value in u for x in np.ravel(value)]
        begun = self.clock()
        results = self._step(number, values)
        self.responses.add(self.clock() - begun)
        self._results = tuple(_shaped(results, port) for port in self._ports)
        self.steps = number + 1
        return self._results

    def _step(self, number: int, values: list[float]) -> tuple[float, ...]:
        assert self.device is not None  # initialize 已確認
        for remaining in range(RETRIES, -1, -1):
            try:
                return self.device.step_controller(number, values, self._size)
            except DeviceTimeoutError as error:
                if not remaining:
                    error.reason += f"，已重送 {RETRIES} 次"
                    raise
                self.retries += 1
        raise AssertionError


def program_problem(code: ControllerCode, info: ControllerInfo | None) -> LabControlError | None:
    """控制板上的程式 ``info`` 和模型產生的 ``code`` 不相符時的原因；相符時是 None。"""
    fix = "由目前的模型重新產生控制器程式，和韌體一起燒錄後再執行"
    if info is None:
        return LabControlError("控制板上沒有控制器程式", fix=fix, block=code.name)
    if info.id != code.id:
        return LabControlError(
            f"控制板上是另一個控制器（識別碼 {info.id:08x}，模型是 {code.id:08x}）；"
            "修改模型的參數後也會不同",
            fix=fix,
            block=code.name,
        )
    return None


def _shaped(results: tuple[float, ...], port: ControllerPort) -> Any:
    dtype = port.kind.dtype
    items = results[port.offset : port.offset + port.size]
    if port.kind is SignalKind.BOOLEAN:
        items = tuple(x != 0 for x in items)
    value = np.array(items, dtype=dtype).reshape(port.shape)
    value.flags.writeable = False
    return value[()]


class Lockstep:
    """``plan`` 交給 ``Simulation`` 執行，開始之前先設定 ``controller.device`` 並連線。

    子系統內的訊號只有接到子系統外的才有數值；子系統內的記錄模組不執行（``code.skipped``）。
    執行中不能調整子系統內的參數，因為參數已經燒錄在控制板上。
    """

    def __init__(self, model: Model, path: str) -> None:
        """``path`` 是子系統的路徑；不能產生控制器程式或不能鎖步時丟出原因。"""
        self.code = generate_controller(model, path)
        plan, tree = compile_model(model), expand(model)
        position = {signal.ref: i for i, signal in enumerate(plan.signals)}

        def source(target: PortRef) -> int:
            return position[trace(tree, target)]

        sources = [source(PortRef(path, port.port)) for port in self.code.inputs]
        # 兩個輸出可能來自同一個訊號，控制板各傳回一份，只需要其中一份。
        outputs: dict[int, ControllerPort] = {}
        for port in self.code.outputs:
            outputs.setdefault(source(PortRef(f"{path}{SEPARATOR}{port.port}", "u")), port)
        self.controller = BoardController(self.code, tuple(outputs.values()))
        remote = Step(
            path,
            self.controller,
            self.controller.sample_time,
            tuple(sources),
            (None,) * len(sources),
            tuple(plan.signals[i].shape for i in sources),
            tuple(outputs),
        )
        self.plan = _replaced(plan, remote)

    @property
    def steps(self) -> int:
        """控制板已經計算幾步。"""
        return self.controller.steps

    @property
    def retries(self) -> int:
        """這次執行中，逾時後重送的次數。"""
        return self.controller.retries

    @property
    def response(self) -> tuple[float, float] | None:
        """每一步由送出要求到收到結果的平均與最長時間（秒），包含重送；還沒計算時為 None。"""
        times = self.controller.responses
        return (times.mean, times.high) if times.count else None

    def realtime(
        self,
        *,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> RealTime:
        """依控制器的取樣週期即時執行的設定，和 ``plan`` 的模擬一起交給 ``Execution``。"""
        self.controller.clock = clock
        return RealTime(exchange=self.code.period, clock=clock, sleep=sleep)


def _replaced(plan: Plan, remote: Step) -> Plan:
    """以 ``remote`` 取代子系統內的全部模組；其他模組維持原本的先後與取樣時間。"""
    prefix = remote.block_id + SEPARATOR
    outside = [step for step in plan.steps if not step.block_id.startswith(prefix)]
    needed = _needed_first(outside, remote)
    parts = [(plan.steps[i], k) for i, k in plan.order]
    parts = [(step, k) for step, k in parts if not step.block_id.startswith(prefix)]
    # 必要的來源在前，因此其他模組都可以排在控制器之後，不必分辨是否使用它的輸出。
    order = [(step, k) for step, k in parts if (step.block_id, k) in needed]
    order += [(remote, 0), *((step, k) for step, k in parts if (step.block_id, k) not in needed)]
    index = {name: i for i, name in enumerate(dict.fromkeys(step.block_id for step, _ in order))}
    steps = list({step.block_id: step for step, _ in order}.values())

    # 子系統內部的訊號不再計算，由訊號表移除，避免被當成有數值。
    kept = sorted(i for step in steps for i in step.outputs)
    moved = {old: new for new, old in enumerate(kept)}
    return Plan(
        tuple(
            replace(
                step,
                sources=tuple(None if i is None else moved[i] for i in step.sources),
                outputs=tuple(moved[i] for i in step.outputs),
            )
            for step in steps
        ),
        tuple(plan.signals[i] for i in kept),
        tuple((index[step.block_id], k) for step, k in order),
        remote.block_id,
    )


def _needed_first(outside: Sequence[Step], remote: Step) -> set[tuple[str, int]]:
    """送出控制器的輸入之前要先算好的模組與它的第幾組輸出；其中有的需要控制器的輸出時，說明是哪一個。"""
    producer = {
        step.outputs[n]: (step, k)
        for step in outside
        for k, group in enumerate(step.block.output_groups)
        for n in group.outputs
    }
    needed: set[tuple[str, int]] = set()
    for port, start in zip(remote.block.input_ports, remote.sources, strict=True):
        assert start is not None  # 子系統的輸入都已接上
        waiting: list[tuple[int, Step | None]] = [(start, None)]  # 訊號與使用它的模組
        while waiting:
            signal, user = waiting.pop()
            if signal not in producer:  # 只可能來自子系統內
                raise _circular(remote, port, user)
            step, k = producer[signal]
            if (step.block_id, k) in needed:
                continue
            needed.add((step.block_id, k))
            sources = (step.sources[n] for n in step.block.output_groups[k].inputs)
            waiting += [(i, step) for i in sources if i is not None]
    return needed


def _circular(remote: Step, port: PortSpec, user: Step | None) -> LabControlError:
    where = "直接接到控制器自己的輸出"
    if user is not None:
        where = f"經過模組「{user.block.name}」，在同一時刻需要控制器的輸出"
    return LabControlError(
        f"輸入「{port.label}」{where}；控制板要先收到全部的輸入才能計算，因此不能鎖步執行",
        fix="在這個回授加入單位延遲（會延後一個取樣週期），或把這條路徑一起收進控制器的子系統",
        block=remote.block.name,
    )
