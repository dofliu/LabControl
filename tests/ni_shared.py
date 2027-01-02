"""兩個程序共用一個裝置的 NI 原廠驅動替身：輸出與看門狗的狀態存在檔案，由時間推算目前的電位。

直接執行時是輸出的程序（``python ni_shared.py 狀態檔 --worker 設定``）。程式被強制結束之後原廠驅動
怎麼處理看門狗，目前不知道，因此由狀態檔的 ``after`` 指定，用來確認測試程式能分辨各種情形：

- ``keep``：看門狗繼續計時，到期時改為安全值。
- ``clear``：看門狗隨著程式清除，輸出停在最後的命令。
- ``low``：看門狗清除，腳位同時重設為低電位。
- ``safe``：立即改為安全值。

``broken`` 是看門狗完全沒有作用，``late`` 是到期的時間增加幾秒。
"""

import json
import os
import sys
import time
from pathlib import Path

from ni_runtime import Hardware, Runtime

PIN = "port0/line0"
START = {
    "pid": 0, "begin": None, "seconds": 0.0, "states": {}, "levels": {}, "expired": False,
    "after": "keep", "broken": False, "late": 0.0,
}  # fmt: skip


def running(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


class Shared:
    """狀態檔；每次整個取代，讀取的一方不會看到寫到一半的內容。"""

    def __init__(self, path):
        self.path = Path(path)

    def load(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    def save(self, **changes):
        state = (self.load() if self.path.exists() else dict(START)) | changes
        part = self.path.with_suffix(f".{os.getpid()}")
        part.write_text(json.dumps(state), encoding="utf-8")
        part.replace(self.path)
        return state

    def now(self):
        """套用看門狗與程式結束的影響，傳回目前的狀態。"""
        state = self.load()
        if state["begin"] is None or state["expired"]:
            return state
        due = state["begin"] + state["seconds"] + state["late"]
        if time.monotonic() > due and not state["broken"]:
            levels = state["levels"] | state["states"]
            return self.save(levels=levels, expired=True)
        if state["after"] != "keep" and not running(state["pid"]):
            levels = {
                "clear": state["levels"],
                "low": dict.fromkeys(state["levels"], False),
                "safe": state["levels"] | state["states"],
            }[state["after"]]
            return self.save(levels=levels, begin=None)
        return state

    def volts(self, pin, high=3.3):
        level = self.now()["levels"].get(pin, 0.0)
        return high * level if isinstance(level, bool) else level


class Machine(Runtime):
    """一個程序中的原廠驅動。輸出的程序把狀態寫入檔案。"""

    now = property(lambda self: time.monotonic(), lambda self, value: None)

    def __init__(self, shared, **devices):
        super().__init__(**devices)
        self.shared = shared
        for hardware in devices.values():
            hardware.expired = shared.now()["expired"] and bool(hardware.guards)

    def _publish(self):
        dogs = [t for t in self.tasks.values() if t.keeper and t.begin is not None]
        if not dogs:
            if self.shared.load()["pid"] == os.getpid():
                self.shared.save(begin=None, levels=self.devices["Dev1"].levels)
            return
        (dog,) = dogs
        self.shared.save(
            pid=os.getpid(),
            begin=dog.begin,
            seconds=dog.seconds,
            states={pin: value for (_, pin), value in dog.states.items()},
            levels=self.devices["Dev1"].levels,
            expired=self.devices["Dev1"].expired,
        )

    def start_task(self, handle):
        super().start_task(handle)
        if self.tasks[handle].keeper:
            self._publish()

    def clear_task(self, handle):
        started = self.tasks[handle].keeper and self.tasks[handle].begin is not None
        super().clear_task(handle)
        if started:
            self._publish()

    def control_watchdog_task(self, handle, action):
        super().control_watchdog_task(handle, action)
        self._publish()

    def _send(self, handle, count, array):
        found = super()._send(handle, count, array)
        self._publish()
        return found


def machine(path):
    """Dev1 有看門狗，輸出接回兩個裝置的類比輸入與 Dev1 的另一個埠；Dev2 只有輸入。"""
    shared = Shared(path)
    lines = tuple(f"port{p}/line{n}" for p in (0, 1) for n in range(2))
    first = Hardware(lines=lines, lines_out=lines, analog_out=("ao0",), guards="AD")
    second = Hardware("USB-6009")
    for hardware in (first, second):
        hardware.signals["ai0"] = lambda t: shared.volts(PIN)
        hardware.signals["ai1"] = lambda t: shared.volts("ao0")
    first.signals["port1/line0"] = lambda t: shared.volts(PIN)
    return Machine(shared, Dev1=first, Dev2=second)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parents[1] / "tools" / "hw_check"))
    import ni_watchdog
    import nidaqmx._library_interpreter as library

    library.LibraryInterpreter = machine(sys.argv[1]).interpreter
    sys.exit(ni_watchdog.work(sys.argv[3]))
