"""同時使用多個裝置時的安全管理：任何一個裝置停用輸出，全部裝置都停用並送出安全值。

例如控制板負責輸出，另一個裝置作為獨立的量測基準；量測中斷時控制板也要停止。每個裝置仍由自己的
``SafeOutputs`` 負責限制、時限與重試，這裡只負責分配通道與連動。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from types import MappingProxyType, TracebackType
from typing import Self

from labcontrol.core.errors import SpecError
from labcontrol.io.device import (
    ChannelError,
    ChannelSpec,
    DeviceState,
    DeviceStateError,
    Reading,
)
from labcontrol.io.safety import (
    OutputLimit,
    OutputState,
    SafeOutputs,
    UnsafeStateError,
    reason_of,
)


def qualified(device: str, channel: str) -> str:
    """群組中的通道名稱，例如「控制板/AI0」。通道名稱不含斜線，因此不會混淆。"""
    return f"{device}/{channel}"


class SafeOutputGroup:
    """多個裝置的安全管理，用法和 ``SafeOutputs`` 相同，可以直接交給 ``RealTime``。

    通道以「裝置名稱/通道名稱」表示，因此裝置的名稱不可重複。成員交給群組後，不可再由其他地方
    連線、啟用或關閉。

    - 讀寫依成員的順序逐一進行，因此各裝置取樣的時刻不同，一個週期的時間是全部裝置的總和。
    - 一次寫入先檢查全部的命令，才送到第一個裝置。
    - 停用與緊急停止先通知全部裝置，再等待結果；沒有回應的裝置不會耽誤其他裝置。
    - 沒有輸出的成員不需要安全值，因此它斷線時不列入「輸出不明」。
    """

    def __init__(self, members: Iterable[SafeOutputs]) -> None:
        self.members = tuple(members)
        if not self.members:
            raise SpecError("沒有任何裝置", fix="加入至少一個 SafeOutputs")
        repeated = [n for n, count in Counter(m.name for m in self.members).items() if count > 1]
        if repeated:
            raise SpecError(f"裝置的名稱重複：{'、'.join(repeated)}", fix="每個裝置使用不同的名稱")
        self._members = {member.name: member for member in self.members}
        self._reason = ""
        for member in self.members:
            member.on_disabled = self._follow(member)

    # 狀態

    @property
    def state(self) -> OutputState:
        """全部裝置都啟用才是啟用；任何一個緊急停止就是緊急停止。"""
        states = {member.state for member in self.members}
        for state in (OutputState.STOPPED, OutputState.CLOSED, OutputState.DISABLED):
            if state in states:
                return state
        return OutputState.ENABLED

    @property
    def device_state(self) -> DeviceState:
        states = {member.device_state for member in self.members}
        for state in (DeviceState.LOST, DeviceState.CLOSED):
            if state in states:
                return state
        return DeviceState.OPEN

    @property
    def command_timeout(self) -> float:
        """有輸出的裝置中最短的命令時限。"""
        return min(member.command_timeout for member in self._writers or self.members)

    @property
    def channels(self) -> Mapping[str, ChannelSpec]:
        return self._merged(lambda member: member.channels)

    @property
    def limits(self) -> Mapping[str, OutputLimit]:
        return self._merged(lambda member: member.limits)

    @property
    def available(self) -> Mapping[str, ChannelSpec]:
        return self._merged(lambda member: member.available)

    @property
    def safe_confirmed(self) -> bool:
        return all(member.safe_confirmed for member in self._writers)

    @property
    def uncertain(self) -> bool:
        return any(member.uncertain for member in self._writers)

    @property
    def reason(self) -> str:
        """最近一次停用輸出的原因，包含最先停用的裝置；啟用後清除。"""
        return self._reason

    # 操作

    def connect(self, *inputs: str) -> Self:
        """依序連線並送出安全值；任何一個失敗時，已連線的都關閉。"""
        chosen: dict[str, list[str]] = {member.name: [] for member in self.members}
        for name in inputs:
            member, channel = self._find(name)
            chosen[member.name].append(channel)
        opened: list[SafeOutputs] = []
        try:
            for member in self.members:
                member.connect(*chosen[member.name])
                opened.append(member)
        except BaseException as error:
            self._note(error, self._each(opened, SafeOutputs.close))
            raise
        if self.state is not OutputState.STOPPED:
            self._reason = "連線後尚未啟用"
        return self

    def enable(self) -> None:
        """允許輸出，只能由操作者明確要求。任何一個不能啟用時，全部維持停用。"""
        for member in self.members:
            if member.state in (OutputState.CLOSED, OutputState.STOPPED):
                member.enable()  # 丟出說明原因的錯誤，不先啟用其他裝置
        for member in self.members:
            member.validate({})  # 先處理還沒完成的停用，以免在啟用後才連動
        if self.state is OutputState.ENABLED:
            return
        self._reason = ""
        try:
            for member in self.members:
                member.enable()
            if self.state is not OutputState.ENABLED:
                raise DeviceStateError(
                    f"啟用期間有裝置停用了輸出（{self._reason}）", fix="排除原因後再啟用輸出"
                )
        except BaseException as error:
            self._trip(error)
            raise

    def disable(self, reason: str = "操作者關閉輸出") -> None:
        """全部送出安全值並停用輸出。任何一個無法確認時丟出 ``UnsafeStateError``。"""
        self._announce(reason)
        self._raise(self._each(self.members, lambda member: member.disable(reason)))

    def emergency_stop(self) -> bool:
        """同時擋下全部裝置的命令並送出安全值；回傳有輸出的裝置是否都確認收到。"""
        self.request_stop()
        for member in self.members:
            member.emergency_stop()
        return self.safe_confirmed

    def request_stop(self) -> None:
        """和 ``emergency_stop`` 相同，但不等待，供介面使用。"""
        for member in self.members:
            member.request_stop()
        self._reason = "緊急停止"

    def reset(self) -> None:
        """解除緊急停止。輸出仍然關閉，須另外啟用。"""
        for member in self.members:
            member.reset()

    def write(self, values: Mapping[str, float | bool]) -> Mapping[str, float | bool] | None:
        """送出命令，回傳實際送出的值；任何一個裝置沒有啟用時都不送出，回傳 None。

        有裝置發生錯誤時，其他裝置送出安全值之後才丟出錯誤。
        """
        try:
            groups: dict[str, dict[str, float | bool]] = {m.name: {} for m in self.members}
            for name, value in values.items():
                member, channel = self._find(name)
                groups[member.name][channel] = value
            for member in self.members:
                member.validate(groups[member.name])
            if self.state is not OutputState.ENABLED:
                return None
            sent: dict[str, float | bool] = {}
            for member in self.members:
                if not groups[member.name]:
                    continue
                part = member.write(groups[member.name])
                if part is None:  # 送出期間停用，其他裝置已經收到通知
                    return None
                sent.update((qualified(member.name, name), x) for name, x in part.items())
            return MappingProxyType(sent)
        except BaseException as error:
            self._trip(error)
            raise

    def read(self, *names: str) -> Reading:
        """逐一讀取各裝置；任何錯誤都會停用全部的輸出。

        各裝置的時鐘不同，因此不提供裝置端的時間。
        """
        try:
            groups: dict[str, list[str]] = {}
            for name in names:
                member, channel = self._find(name)
                groups.setdefault(member.name, []).append(channel)
            values: dict[str, float | bool] = {}
            for member in self.members:
                if names and member.name not in groups:
                    continue
                part = member.read(*groups.get(member.name, ())).values
                values.update((qualified(member.name, name), x) for name, x in part.items())
            return Reading(MappingProxyType(values))
        except BaseException as error:
            self._trip(error)
            raise

    def check(self) -> None:
        """檢查每個裝置的時限與安全值；連線期間各裝置的背景執行緒也會檢查。"""
        for member in self.members:
            member.check()

    def close(self) -> None:
        """全部送出安全值並關閉連線；一個失敗時仍會關閉其他裝置。"""
        self._announce("已關閉連線")
        self._raise(self._each(self.members, SafeOutputs.close))

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        try:
            self.close()
        except Exception as problem:
            if error is None:
                raise
            error.add_note(str(problem))  # 不蓋掉原本的錯誤

    # 內部

    @property
    def _writers(self) -> tuple[SafeOutputs, ...]:
        return tuple(member for member in self.members if member.channels)

    def _merged[T](self, part: Callable[[SafeOutputs], Mapping[str, T]]) -> Mapping[str, T]:
        return {
            qualified(member.name, name): value
            for member in self.members
            for name, value in part(member).items()
        }

    def _find(self, name: str) -> tuple[SafeOutputs, str]:
        device, _, channel = name.rpartition("/")
        member = self._members.get(device)
        if member is None:
            raise ChannelError(
                f"通道「{name}」沒有指定使用中的裝置",
                fix=f"寫成「裝置名稱/通道名稱」，裝置是其中一個：{'、'.join(self._members)}",
            )
        return member, channel

    def _follow(self, source: SafeOutputs) -> Callable[[str], None]:
        """``source`` 停用輸出時，通知其他裝置；由持有 ``source`` 的鎖的執行緒呼叫，不可等待。"""

        def follow(reason: str) -> None:
            where = f"裝置「{source.name}」"
            text = reason if where in reason else f"{where}：{reason}"
            if not self._reason:
                self._reason = text
            for member in self.members:
                if member is not source:
                    member.request_disable(text)

        return follow

    def _announce(self, reason: str) -> None:
        """先通知全部裝置，讓各自的背景執行緒立即送出安全值。"""
        if self.state is OutputState.ENABLED:
            self._reason = reason
        for member in self.members:
            member.request_disable(reason)

    def _trip(self, error: BaseException) -> None:
        """讀寫失敗後全部停用，並等待安全值送出；無法確認的裝置附註在 ``error``。"""
        self._announce(reason_of(error))
        # 發生錯誤的裝置已經試過一次，不再等待它，之後由它的背景執行緒重試。
        failed = getattr(error, "device", None)
        others = [member for member in self.members if member.name != failed]
        self._note(error, self._each(others, lambda member: member.disable(reason_of(error))))

    def _each(
        self, members: Iterable[SafeOutputs], action: Callable[[SafeOutputs], object]
    ) -> list[Exception]:
        """對每個裝置執行，一個失敗不影響其他裝置；回傳全部的錯誤。"""
        errors: list[Exception] = []
        for member in members:
            try:
                action(member)
            except Exception as error:  # 驅動的缺陷也不可妨礙其他裝置
                if not (isinstance(error, UnsafeStateError) and not member.channels):
                    errors.append(error)
        return errors

    @staticmethod
    def _note(error: BaseException, problems: Iterable[Exception]) -> None:
        for problem in problems:
            error.add_note(str(problem))

    def _raise(self, errors: list[Exception]) -> None:
        """丟出最嚴重的錯誤，其他的附註在後面。"""
        if not errors:
            return
        errors.sort(key=lambda error: not isinstance(error, UnsafeStateError))
        self._note(errors[0], errors[1:])
        raise errors[0]
