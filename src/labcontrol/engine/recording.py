"""記錄訊號與模擬結果。緩衝區由引擎在主要時間步寫入，結果是獨立的副本。"""

from __future__ import annotations

import threading
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from labcontrol.core.block import Recording
from labcontrol.core.errors import LabControlError
from labcontrol.core.model import PortRef, Problem, Severity
from labcontrol.core.signals import EnumSpec, SignalKind
from labcontrol.core.units import Temperature, conversion
from labcontrol.engine.compiler import Plan, Signal, Step

_FIRST_CAPACITY = 1024


class ResultError(LabControlError):
    """結果中沒有要找的資料，或資料不能做這個處理。"""


@dataclass(frozen=True, eq=False)
class Series:
    """一個訊號的紀錄。``values`` 的第一個維度是時間，單位是 SI；``unit`` 為 None 表示未指定。"""

    name: str
    source: PortRef
    kind: SignalKind
    unit: str | None
    temperature: Temperature | None
    enum: EnumSpec | None
    values: np.ndarray

    def to(self, unit: str) -> np.ndarray:
        """換算成其他單位的數值，例如把 rad/s 換成 rpm。"""
        if self.unit is None:
            raise ResultError(
                f"訊號「{self.name}」沒有指定單位，不能換算", fix="直接使用 values，並自行確認單位"
            )
        return conversion(self.unit, unit, self.temperature).apply(self.values)

    def elements(self) -> Iterator[tuple[str, np.ndarray]]:
        """逐一列出每個元素的名稱與數值。向量與矩陣的名稱後面加上由 1 開始的編號。"""
        for index in np.ndindex(self.values.shape[1:]):
            position = f"({','.join(str(i + 1) for i in index)})" if index else ""
            yield f"{self.name}{position}", self.values[(slice(None), *index)]


@dataclass(frozen=True, eq=False)
class Record:
    """一個記錄模組的資料。所有 ``series`` 共用 ``time``（秒，嚴格遞增，間隔不一定相同）。

    ``dropped`` 是因筆數上限而沒有保留的筆數；``variable`` 只有記錄到工作區的模組才有。
    """

    block_id: str
    name: str
    recording: Recording
    time: np.ndarray
    series: tuple[Series, ...]
    dropped: int

    @property
    def variable(self) -> str | None:
        return self.recording.variable

    @property
    def values(self) -> np.ndarray:
        """只有一個訊號時的數值。"""
        if len(self.series) != 1:
            raise ResultError(
                f"有 {len(self.series)} 個訊號，不能直接取 values",
                fix="改用 series 取得其中一個訊號，例如 record.series[0].values",
                block=self.name,
            )
        return self.series[0].values


@dataclass(frozen=True, eq=False)
class Result:
    """到目前為止的紀錄，之後繼續模擬不會改變它。

    ``variables`` 是「變數名稱 → 紀錄」；``problems`` 說明哪些紀錄不完整。
    """

    records: tuple[Record, ...]

    def __getitem__(self, name: str) -> Record:
        """以記錄模組的名稱取得紀錄。"""
        for record in self.records:
            if record.name == name:
                return record
        names = "、".join(r.name for r in self.records)
        raise ResultError(
            f"沒有模組「{name}」的紀錄",
            fix=f"可用的紀錄：{names or '（無，先加入示波器資料模組）'}",
        )

    @property
    def variables(self) -> Mapping[str, Record]:
        return MappingProxyType({r.variable: r for r in self.records if r.variable is not None})

    @property
    def problems(self) -> tuple[Problem, ...]:
        return tuple(
            Problem(Severity.WARNING, r.block_id, _limit_reached(r.name, r.recording, r.dropped))
            for r in self.records
            if r.dropped
        )


@dataclass(frozen=True, eq=False)
class NewData:
    """``RecordReader`` 上次讀取之後新增的資料。

    ``missed`` 是這段期間應記錄、但因筆數上限而讀不到的筆數；不為 0 時，``record`` 和先前讀到的
    資料不相連。``restarted`` 表示先前讀到的不屬於這次模擬，應先清除；第一次讀取時也是 True。
    """

    record: Record
    missed: int
    restarted: bool


class RecordingLimitWarning(UserWarning):
    """紀錄達到筆數上限，之後的結果不完整。"""


def _limit_reached(name: str, recording: Recording, dropped: int = 0) -> LabControlError:
    lost = "最早的" if recording.keep == "latest" else "後來的"
    count = f" {dropped} 筆" if dropped else ""
    return LabControlError(
        f"紀錄達到上限 {recording.limit} 筆，沒有保留{lost}{count}資料",
        fix="加大筆數上限或抽樣間隔，或縮短模擬時間",
        block=name,
    )


class Recorder:
    """一個記錄模組的緩衝區。容量隨資料加倍成長，到上限為止；之後覆寫最舊的或不再寫入。"""

    def __init__(self, step: Step, plan: Plan, rate: tuple[int, int] | None) -> None:
        recording = step.block.define_recording()
        assert recording is not None
        self._recording = recording
        self.block_id = step.block_id
        self._name = step.block.name
        # 記錄模組的輸入都是必接，因此一定有來源。
        self._positions = tuple(i for i in step.sources if i is not None)
        self._signals = tuple(plan.signals[i] for i in self._positions)
        self._labels = _labels(self._signals, plan)
        # 連續模組每個主要時間步都是取樣時刻。
        self._period, self._offset = rate or (1, 0)
        self._continuous = rate is None
        self._run = 0  # 第幾次模擬，讓讀取的一方知道資料已重新開始
        self.clear()

    def clear(self) -> None:
        self._run += 1
        self._total = 0  # 應記錄的筆數，包含沒有保留的
        self._allocate(min(_FIRST_CAPACITY, self._recording.limit))

    def write(self, count: int, event: float | None, time: float, table: Sequence[Any]) -> bool:
        """記錄目前時刻；不是這個模組的取樣時刻時略過。回傳是否剛達到上限而開始捨棄。

        ``count`` 是主要時間步的編號；停在零交越時 ``event`` 不是 None，只有連續且不抽樣時才記錄，
        因此抽樣後的時間間隔固定。
        """
        every = self._recording.every
        if event is not None:
            if not self._continuous or every > 1:
                return False
        elif (count - self._offset) % (self._period * every):  # 偏移小於週期，開始前不會整除
            return False
        limit = self._recording.limit
        row = self._total
        self._total += 1
        if row >= limit:
            if self._recording.keep == "first":
                return row == limit
            row %= limit
        elif row == len(self._time):
            self._grow(min(2 * row, limit))
        self._time[row] = time
        for column, position in zip(self._columns, self._positions, strict=True):
            column[row] = table[position]
        return self._total == limit + 1

    def warn(self) -> None:
        warnings.warn(
            RecordingLimitWarning(str(_limit_reached(self._name, self._recording))), stacklevel=6
        )

    def snapshot(self) -> Record:
        return self._copy(0)

    def since(self, run: int, row: int) -> tuple[NewData, int, int]:
        """第 ``run`` 次模擬已讀到第 ``row`` 筆之後的資料，以及下次要傳入的兩個值。"""
        restarted = run != self._run
        row = 0 if restarted else row
        record = self._copy(row)
        missed = self._total - row - len(record.time)
        return NewData(record, missed, restarted), self._run, self._total

    def _copy(self, first: int) -> Record:
        """複製第 ``first`` 筆（由 0 起算，包含沒有保留的）以後仍保留的資料。"""
        limit, total = self._recording.limit, self._total
        dropped = max(0, total - limit)
        if self._recording.keep == "latest":
            first, last = max(first, dropped), total
        else:
            last = min(total, limit)
            first = min(first, last)
        start = first % limit
        stop = start + last - first
        wrapped = max(0, stop - limit)  # 覆寫過時，較新的資料接續在緩衝區開頭

        def ordered(column: np.ndarray) -> np.ndarray:
            result = np.concatenate([column[start : stop - wrapped], column[:wrapped]])
            result.flags.writeable = False
            return result

        series = tuple(
            Series(
                label,
                signal.ref,
                signal.port.kind,
                signal.port.unit,
                signal.port.temperature,
                signal.port.enum,
                ordered(column),
            )
            for label, signal, column in zip(
                self._labels, self._signals, self._columns, strict=True
            )
        )
        return Record(
            self.block_id, self._name, self._recording, ordered(self._time), series, dropped
        )

    def _allocate(self, capacity: int) -> None:
        self._time = np.empty(capacity)
        self._columns = [np.empty((capacity, *s.shape), s.port.kind.dtype) for s in self._signals]

    def _grow(self, capacity: int) -> None:
        time, columns = self._time, self._columns
        self._allocate(capacity)
        for new, old in zip([self._time, *self._columns], [time, *columns], strict=True):
            new[: len(old)] = old


class RecordReader:
    """逐次讀取一個記錄模組新增的資料，供即時顯示使用；由 ``Simulation.reader`` 建立。

    可在其他執行緒執行模擬時讀取。每個讀取者各自記住讀到哪裡，互不影響；同一個讀取者只能由
    一個執行緒使用。讀得慢不會拖住計算：來不及讀就被覆寫的筆數列在 ``NewData.missed``。
    """

    def __init__(self, recorder: Recorder, lock: threading.Lock) -> None:
        self._recorder = recorder
        self._lock = lock
        self._run = self._row = 0

    def read(self) -> NewData:
        """上次讀取之後新增的資料；第一次讀取時是目前保留的全部資料。沒有新資料時長度為 0。"""
        with self._lock:
            data, self._run, self._row = self._recorder.since(self._run, self._row)
        return data


def _labels(signals: tuple[Signal, ...], plan: Plan) -> tuple[str, ...]:
    """訊號名稱：來源模組的名稱；來源有多個輸出時再加上埠的名稱。"""
    blocks = {s.block_id: s.block for s in plan.steps}
    return tuple(
        blocks[s.ref.block_id].name
        + (f"：{s.port.label}" if len(blocks[s.ref.block_id].output_ports) > 1 else "")
        for s in signals
    )
