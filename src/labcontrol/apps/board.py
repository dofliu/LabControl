"""由圖形介面使用控制器在環：選擇的內容、執行前的檢查，以及不阻塞介面的連線。

控制板只計算控制器，不選用任何通道，因此不會驅動腳位，也不經過安全管理。
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from dataclasses import dataclass

from labcontrol.apps.background import Lookup
from labcontrol.apps.checking import prepare
from labcontrol.apps.lockstep import Lockstep
from labcontrol.core.hierarchy import Subsystem
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings
from labcontrol.engine.simulation import Simulation
from labcontrol.io.device import Device, DeviceState
from labcontrol.io.drivers import Driver
from labcontrol.io.protocol import ControllerInfo


@dataclass(frozen=True)
class BoardChoice:
    """使用者選擇的內容；``path`` 是由控制板計算的子系統。"""

    path: str = ""
    realtime: bool = False
    driver: str = ""
    address: str = ""


def subsystems(model: Model) -> dict[str, str]:
    """模型中的全部子系統：路徑 → 含路徑的名稱。"""
    return {path: name for path, name, node in model.walk() if isinstance(node.block, Subsystem)}


def prepare_lockstep(
    model: Model, settings: SimulationSettings, path: str, *, realtime: bool
) -> tuple[Lockstep, Simulation]:
    """建立由控制板計算 ``path`` 的模擬，還沒有指定控制板；不能執行時丟出原因。"""
    lockstep = Lockstep(model, path)
    simulation = prepare(model, settings, lockstep.plan)
    if realtime:
        lockstep.realtime().link(simulation)  # 只檢查週期與求解器，不開始計時
    return lockstep, simulation


def examine_lockstep(
    model: Model, settings: SimulationSettings, path: str, *, realtime: bool
) -> Lockstep:
    """檢查能否執行，不能時丟出原因。不執行自訂程式碼，``model`` 的同意狀態不變，結果不可用來執行。"""
    model = model.copy()
    model.approve_code(model.pending_code)
    return prepare_lockstep(model, settings, path, realtime=realtime)[0]


class BoardLink:
    """和一塊控制板的連線。建立時就在背景連接；各方法都不等待通訊，由介面的定時器查看結果。

    ``info`` 是連接時控制板上的控制器程式，None 表示沒有。連線中斷後不自動重新連接。
    """

    def __init__(
        self, driver: Driver, address: str, secrets: Mapping[str, str] | None = None
    ) -> None:
        self.address = address
        self.verification = driver.device.verification_label()
        self.info: ControllerInfo | None = None
        self._opening: Lookup[Device] = Lookup(lambda: self._open(driver, secrets))
        self._closing: Lookup[None] | None = None

    def _open(self, driver: Driver, secrets: Mapping[str, str] | None) -> Device:
        device = driver.identify(self.address, secrets=secrets).connect()
        try:
            self.info = device.controller()
        except BaseException:
            with contextlib.suppress(Exception):  # 查詢失敗的原因比較重要
                device.close()
            raise
        return device

    def _close(self) -> None:
        device = self._opening.result
        if device is not None and device.state is not DeviceState.CLOSED:
            device.close()

    @property
    def device(self) -> Device | None:
        """已連接的控制板；連接中或沒有連上時是 None。"""
        return self._opening.result if self._opening.done else None

    @property
    def connecting(self) -> bool:
        return not self._opening.done

    @property
    def closing(self) -> bool:
        return self._closing is not None and not self._closing.done

    @property
    def closed(self) -> bool:
        """已經關閉，或沒有連上；連接埠可以由其他地方使用。"""
        if self._closing is not None:
            return self._closing.done
        return self._opening.done and self._opening.result is None

    @property
    def ready(self) -> bool:
        """可以用來執行。"""
        device = self.device
        return self._closing is None and device is not None and device.state is DeviceState.OPEN

    @property
    def lost(self) -> bool:
        device = self.device
        return self._closing is None and device is not None and device.state is DeviceState.LOST

    @property
    def error(self) -> Exception | None:
        """連接或關閉失敗的原因。"""
        if self._opening.done and self._opening.error is not None:
            return self._opening.error
        done = self._closing is not None and self._closing.done
        return self._closing.error if done else None

    def close(self) -> None:
        """關閉連線；還在連接時，等連接結束後關閉。"""
        if self._closing is None:
            self._closing = Lookup(self._close, after=self._opening)

    def wait(self, timeout: float | None = None) -> bool:
        """等到目前的動作結束；超過 ``timeout`` 秒時回傳 False。"""
        return (self._closing or self._opening).wait(timeout)
