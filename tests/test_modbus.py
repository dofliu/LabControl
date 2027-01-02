"""Modbus TCP 輸入：和手算的內容、pymodbus 的伺服器，以及行為由測試指定的伺服器比對。"""

import random
import struct
import time

import pytest

pytest.importorskip("pymodbus")

from modbus_server import HOST, RunningServer, ScriptedServer, registers, reply
from pymodbus.client.mixin import ModbusClientMixin

from labcontrol.core.errors import LabControlError
from labcontrol.io.device import (
    ChannelKind,
    ChannelSpec,
    DeviceDataError,
    DeviceError,
    DeviceLostError,
    DeviceState,
    DeviceStateError,
    DeviceTimeoutError,
    Direction,
)
from labcontrol.io.deviceconfig import (
    DeviceConfig,
    create_device,
    dump_config,
    find_problems,
    parse_config,
)
from labcontrol.io.drivers import ListedChannel, load_drivers
from labcontrol.io.modbus import ModbusTcpDriver
from labcontrol.io.safety import OutputLimit, SafeOutputs

ANALOG, DIGITAL, COUNTER = ChannelKind.ANALOG, ChannelKind.DIGITAL, ChannelKind.COUNTER
EVERY_ORDER = ("abcd", "cdab", "badc", "dcba")


def listed(name="AI0", address=0, kind=ANALOG, *, low=-1e30, high=1e30, unit="V", **settings):
    """``source_unit`` 是裝置的單位。"""
    if "source_unit" in settings:
        settings["unit"] = settings.pop("source_unit")
    if kind is DIGITAL:
        spec = ChannelSpec(name, kind, Direction.INPUT)
    elif kind is COUNTER:
        spec = ChannelSpec(name, kind, Direction.INPUT, -(2**31), 2**32 - 1)
    else:
        spec = ChannelSpec(name, kind, Direction.INPUT, low, high, unit)
    return ListedChannel(spec, {"address": address, **settings})


def config(port, *channels, timeout=1.0, address=HOST, **settings):
    return DeviceConfig(
        "水槽", "labcontrol.modbus_tcp", f"{address}:{port}", timeout, settings, channels
    )


def make(port, *channels, **options):
    return create_device(config(port, *channels, **options), ModbusTcpDriver(), environ={})


def read(port, *channels, **options):
    with make(port, *channels, **options).connect(*(c.spec.name for c in channels)) as device:
        return dict(device.read().values)


@pytest.fixture
def serve():
    made = []

    def start(kind, *args):
        made.append(kind(*args))
        return made[-1]

    yield start
    for server in made:
        server.stop()


# --- 數值 ---

# 手算的內容：每列是數值與標準順序（ABCD）的暫存器。
KNOWN = [
    ("uint16", 65535, [0xFFFF]),
    ("int16", -2, [0xFFFE]),
    ("uint32", 0x12345678, [0x1234, 0x5678]),
    ("int32", -2, [0xFFFF, 0xFFFE]),
    ("float32", 25.0, [0x41C8, 0x0000]),  # 1.5625 × 2⁴
    ("float32", -0.15625, [0xBE20, 0x0000]),  # IEEE 754 說明常用的例子
    ("uint64", 0x0001000200030004, [1, 2, 3, 4]),
    ("int64", -(2**33), [0xFFFF, 0xFFFE, 0x0000, 0x0000]),
    ("float64", 1.5, [0x3FF8, 0, 0, 0]),
]


def swapped(words):
    return [word >> 8 | (word & 0xFF) << 8 for word in words]


@pytest.mark.parametrize(("type_", "value", "words"), KNOWN)
def test_types_and_orders_match_contents_worked_out_by_hand(serve, type_, value, words):
    sent = {
        "abcd": words,
        "cdab": words[::-1],
        "badc": swapped(words),
        "dcba": swapped(words[::-1]),
    }
    blocks = {100 * n: sent[order] for n, order in enumerate(EVERY_ORDER)}
    for table in ("holding", "input"):
        server = serve(RunningServer, {1: {table: blocks}})
        found = read(
            server.port,
            *(
                listed(f"A{n}", 100 * n, table=table, type=type_, order=order)
                for n, order in enumerate(EVERY_ORDER)
            ),
        )
        assert found == dict.fromkeys(("A0", "A1", "A2", "A3"), float(value))


def test_random_values_match_the_other_implementation(serve):
    """由 pymodbus 編碼，包含相連、重疊與不相連的位址，以及各種分批的大小。"""
    rng = random.Random(7)
    names = ModbusClientMixin.DATATYPE
    draw = {
        "uint16": lambda: rng.randrange(2**16),
        "int16": lambda: rng.randrange(-(2**15), 2**15),
        "uint32": lambda: rng.randrange(2**32),
        "int32": lambda: rng.randrange(-(2**31), 2**31),
        "float32": lambda: struct.unpack("f", struct.pack("f", rng.uniform(-1e6, 1e6)))[0],
        "uint64": lambda: rng.randrange(2**64),
        "int64": lambda: rng.randrange(-(2**63), 2**63),
        "float64": lambda: rng.uniform(-1e20, 1e20),
    }
    for _ in range(12):
        blocks, channels, expected, address = {}, [], {}, rng.randrange(50)
        for n in range(60):
            type_, little = rng.choice(list(draw)), rng.random() < 0.5
            value = draw[type_]()
            words = ModbusClientMixin.convert_to_registers(
                value, names[type_.upper()], word_order="little" if little else "big"
            )
            blocks[address] = words
            channels.append(
                listed(f"A{n}", address, type=type_, order="cdab" if little else "abcd")
            )
            expected[f"A{n}"] = float(value)
            address += len(words) + rng.choice((0, 0, 0, 1, 7))
        server = serve(RunningServer, {1: {"holding": blocks}})
        rng.shuffle(channels)
        assert read(server.port, *channels, largest=rng.randint(4, 125)) == expected


def test_coils_and_bits(serve):
    rng = random.Random(3)
    bits = [rng.random() < 0.5 for _ in range(2300)]  # 超過一個要求的上限 2000
    server = serve(RunningServer, {1: {"coil": {7: bits}, "discrete": {0: bits[::-1]}}})
    coils = [listed(f"C{n}", 7 + n, DIGITAL, table="coil") for n in range(2300)]
    others = [listed(f"D{n}", n, DIGITAL, table="discrete") for n in range(40)]
    found = read(server.port, *coils, *others)
    assert [found[f"C{n}"] for n in range(2300)] == bits
    assert [found[f"D{n}"] for n in range(40)] == bits[::-1][:40]
    assert server.requests[:3] == [(1, 1, 7, 2000), (1, 1, 2007, 300), (1, 2, 0, 40)]

    word = 0b1000_0000_0000_0101
    server = serve(RunningServer, {1: {"holding": {9: [word], 20: swapped([word])}}})
    found = read(
        server.port,
        *(listed(f"B{n}", 9, DIGITAL, bit=n) for n in range(16)),
        *(listed(f"S{n}", 20, DIGITAL, bit=n, order="badc") for n in range(16)),
    )
    assert [n for n in range(16) if found[f"B{n}"]] == [0, 2, 15]
    assert [n for n in range(16) if found[f"S{n}"]] == [0, 2, 15]
    assert server.requests[0] == (1, 3, 9, 1)  # 同一個暫存器只讀一次


def test_scale_offset_and_units(serve):
    server = serve(
        RunningServer, {1: {"holding": {0: [253, 0xFF38, 1000], 50: [0, 70000 - 65536]}}}
    )
    found = read(
        server.port,
        listed("T1", 0, unit="K", scale=0.1, source_unit="degC"),
        listed("T2", 1, unit="K", type="int16", scale=0.1, offset=5.0, source_unit="degC"),
        listed("P", 2, unit="Pa", scale=0.01, source_unit="bar"),
        listed("N", 50, COUNTER, type="uint32", order="abcd"),
    )
    assert found["T1"] == pytest.approx(25.3 + 273.15, abs=1e-9)
    assert found["T2"] == pytest.approx(-20.0 + 5.0 + 273.15, abs=1e-9)
    assert found["P"] == pytest.approx(10e5, rel=1e-12)
    assert found["N"] == 4464 and type(found["N"]) is int


# --- 要求的分批 ---


def test_only_listed_addresses_are_requested(serve):
    server = serve(RunningServer, {5: {"holding": {10: [1, 2, 3], 14: [4, 5], 300: [6]}}})
    channels = [
        listed("A", 10),
        listed("B", 11, type="uint32"),
        listed("C", 14),
        listed("D", 15),
        listed("E", 300),
        listed("F", 999),  # 沒有選用，因此不會讀取
    ]
    with make(server.port, *channels, unit_id=5).connect("A", "B", "C", "D", "E") as device:
        server.requests.clear()
        device.read()
        assert server.requests == [(5, 3, 10, 3), (5, 3, 14, 2), (5, 3, 300, 1)]
        server.requests.clear()
        assert dict(device.read("C").values) == {"C": 4.0}
        assert server.requests == [(5, 3, 14, 1)]


def test_a_value_is_never_split_between_requests(serve):
    """分開讀取時，可能一半是舊的數值、一半是新的。"""
    server = serve(RunningServer, {1: {"holding": {0: list(range(300))}}})
    channels = [listed(f"A{n}", 1 + 2 * n, type="uint32") for n in range(140)]
    found = read(server.port, *channels)
    assert found == {f"A{n}": float((1 + 2 * n) << 16 | 2 + 2 * n) for n in range(140)}
    server.requests.clear()
    read(server.port, *channels, largest=5)
    assert {count for *_, count in server.requests} == {4}
    assert all(start % 2 == 1 for _, _, start, _ in server.requests)


def test_overlapping_values_share_the_registers(serve):
    """較長的數值包含其他通道的位址時，範圍須涵蓋全部。"""
    server = serve(RunningServer, {1: {"holding": {10: [1, 2, 3, 4, 5]}}})
    found = read(
        server.port,
        listed("A", 10, type="uint64"),
        listed("B", 11),
        listed("C", 12, type="uint32"),
        listed("D", 14),
    )
    assert found == {"A": float(0x0001000200030004), "B": 2.0, "C": 196612.0, "D": 5.0}
    assert server.requests[0] == (1, 3, 10, 5)
    found = read(server.port, listed("A", 10, type="uint64"), listed("B", 11))
    assert found == {"A": float(0x0001000200030004), "B": 2.0}


def test_stations_behind_one_gateway_can_be_used_together(serve):
    server = serve(RunningServer, {1: {"holding": {0: [10]}}, 2: {"holding": {0: [20]}}})
    with make(server.port, listed(), unit_id=1).connect("AI0") as first:
        with make(server.port, listed(), unit_id=2).connect("AI0") as second:
            assert [d.read().values["AI0"] for d in (first, second, first)] == [10.0, 20.0, 10.0]


def test_the_time_limit_covers_every_request(serve):
    def slow(connection, count, number, unit, function, address, quantity):
        time.sleep(0.12)
        connection.sendall(reply(number, unit, registers(function, *[1] * quantity)))

    server = serve(ScriptedServer, slow)
    channels = [listed(f"A{n}", 10 * n) for n in range(5)]
    device = make(server.port, *channels, timeout=0.4)
    start = time.monotonic()
    with pytest.raises(DeviceTimeoutError, match="5 個要求中的第 4 個") as found:
        device.connect(*(c.spec.name for c in channels))
    assert time.monotonic() - start < 0.55
    assert "保持暫存器 30 " in found.value.reason and found.value.channel == "A3"
    with device.connect("A0", "A1") as device:  # 較少的要求可以完成
        assert dict(device.read().values) == {"A0": 1.0, "A1": 1.0}


# --- 不正常的情形 ---


def faulty(serve, answer, *channels, timeout=0.3, **settings):
    """第一個要求（連線時）正常，之後由 ``answer`` 決定。"""

    def act(connection, count, number, unit, function, address, quantity):
        if count == 1:
            connection.sendall(reply(number, unit, registers(function, *[7] * quantity)))
            return None
        return answer(connection, count, number, unit, function, address, quantity)

    server = serve(ScriptedServer, act)
    channels = channels or (listed(),)
    device = make(server.port, *channels, timeout=timeout, **settings)
    return server, device.connect(*(c.spec.name for c in channels))


def test_a_late_reply_is_not_taken_for_the_next_one(serve):
    def late(connection, count, number, unit, function, address, quantity):
        time.sleep(0.4 if count == 2 else 0.0)
        connection.sendall(reply(number, unit, registers(function, count)))

    server, device = faulty(serve, late)
    with device:
        start = time.monotonic()
        with pytest.raises(DeviceTimeoutError, match="0.3 秒內沒有回應"):
            device.read()
        assert time.monotonic() - start < 0.4
        assert device.state is DeviceState.OPEN
        assert device.read().values["AI0"] == 3.0
        assert device.read().values["AI0"] == 4.0
    assert server.connections == 1  # 沒有自行重新連線


@pytest.mark.parametrize("cut", [1, 6, 7, 8, 9, 10])
def test_a_reply_cut_by_the_time_limit_keeps_its_place(serve, cut):
    def split(connection, count, number, unit, function, address, quantity):
        data = reply(number, unit, registers(function, count))
        connection.sendall(data[:cut])
        time.sleep(0.35 if count == 2 else 0.01)
        connection.sendall(data[cut:])

    _, device = faulty(serve, split)
    with device:
        with pytest.raises(DeviceTimeoutError):
            device.read()
        assert [device.read().values["AI0"] for _ in range(3)] == [3.0, 4.0, 5.0]


def test_replies_sent_together(serve):
    def together(connection, count, number, unit, function, address, quantity):
        old = reply(number - 1, unit, registers(function, 999))
        connection.sendall(old + reply(number, unit, registers(function, count)) + old)

    _, device = faulty(serve, together)
    with device:
        assert [device.read().values["AI0"] for _ in range(3)] == [2.0, 3.0, 4.0]


def test_numbers_start_again_after_65535(serve, monkeypatch):
    server = serve(RunningServer, {1: {"holding": {0: [5]}}})
    with make(server.port, listed()).connect("AI0") as device:
        device._link._number = 65534
        assert [device.read().values["AI0"] for _ in range(3)] == [5.0] * 3


@pytest.mark.parametrize(
    ("pdu", "unit", "reason"),
    [
        (lambda f: registers(f), 1, "有 0 個位元組，應該是 2 個"),
        (lambda f: registers(f, 1, 2), 1, "有 4 個位元組，應該是 2 個"),
        (lambda f: bytes([f, 4, 0, 1]), 1, "有 2 個位元組，應該是 2 個"),
        (lambda f: bytes([f]), 1, "有 0 個位元組"),
        (lambda f: registers(f + 1, 1), 1, "功能碼是 4，不是 3"),
        (lambda f: bytes([0x84, 2]), 1, "功能碼是 132，不是 3"),
        (lambda f: bytes([0x83, 2, 0]), 1, "功能碼是 131"),
        (lambda f: registers(f, 1), 2, "來自站號 2，不是 1"),
    ],
)
def test_malformed_replies_are_explained(serve, pdu, unit, reason):
    def wrong(connection, count, number, _, function, address, quantity):
        good = count > 2
        answer = registers(function, count) if good else pdu(function)
        connection.sendall(reply(number, 1 if good else unit, answer))

    _, device = faulty(serve, wrong)
    with device:
        with pytest.raises(DeviceDataError, match=reason) as found:
            device.read()
        assert found.value.channel == "AI0"
        assert device.read().values["AI0"] == 3.0  # 只有這一個回應不能使用


@pytest.mark.parametrize(
    "data",
    [
        b"HTTP/1.1 400 Bad Request\r\n",
        b"\0\2\0\0\0\1\1",  # 沒有內容
        b"\0\2\0\0\1\0\1",  # 太長
        b"\0\2\0\5\0\5\1\3\2\0\1",  # 只有協定的代號不同
    ],
)
def test_another_protocol_ends_the_connection(serve, data):
    _, device = faulty(serve, lambda connection, *_: connection.sendall(data))
    with device:
        with pytest.raises(DeviceLostError, match="不是 Modbus TCP 的格式"):
            device.read()
        assert device.state is DeviceState.LOST
        with pytest.raises(DeviceStateError):
            device.read()


def test_a_lost_connection_is_reported_at_once(serve):
    server, device = faulty(serve, lambda *_: False, timeout=5.0)
    with device:
        start = time.monotonic()
        with pytest.raises(DeviceLostError, match="連線中斷"):
            device.read()
        assert time.monotonic() - start < 1.0 and device.state is DeviceState.LOST
    assert server.connections == 1
    with device.connect("AI0"):  # 由使用者重新連線
        pass
    assert server.connections == 2


@pytest.mark.parametrize(
    ("code", "error", "reason"),
    [
        (1, DeviceError, "不支援這個功能"),
        (2, DeviceError, "沒有這個位址"),
        (3, DeviceError, "不接受這個數量"),
        (4, DeviceError, "內部錯誤"),
        (6, DeviceError, "忙碌"),
        (10, DeviceError, "沒有通往這個站號的路徑"),
        (11, DeviceTimeoutError, "閘道後方的裝置沒有回應"),
        (99, DeviceError, "例外碼 99"),
    ],
)
def test_refusals_are_explained(serve, code, error, reason):
    def refuse(connection, count, number, unit, function, address, quantity):
        connection.sendall(reply(number, unit, bytes([function | 0x80, code])))

    _, device = faulty(serve, refuse, listed("A", 4), listed("B", 5))
    with device:
        with pytest.raises(DeviceError, match=reason) as found:
            device.read()
        assert type(found.value) is error and "保持暫存器 4 到 5" in found.value.reason
        assert "通道 A、B" in found.value.reason and found.value.channel is None
        assert device.state is DeviceState.OPEN
        with pytest.raises(DeviceError) as found:
            device.read("B")
        assert found.value.channel == "B" and "通道 " not in found.value.reason


def test_missing_addresses_and_stations_are_found_when_connecting(serve):
    server = serve(RunningServer, {1: {"holding": {0: [1]}}})
    device = make(server.port, listed("A", 0), listed("B", 5))
    with pytest.raises(DeviceError, match="保持暫存器 5.*沒有這個位址") as found:
        device.connect("A", "B")
    assert found.value.channel == "B" and device.state is DeviceState.CLOSED
    with device.connect("A"):
        pass
    with pytest.raises(DeviceError):
        make(server.port, listed("A", 0), unit_id=9).connect("A")


@pytest.mark.parametrize(
    ("words", "options", "reason"),
    [
        ([0x7FC0, 0], {"type": "float32"}, "0x7FC0 0x0000.*nan"),
        ([0xFF80, 0], {"type": "float32"}, "-inf"),
        ([500], {"high": 100.0}, "0x01F4.*500 V 超出範圍"),
        ([0x7FEF, 0xFFFF, 0xFFFF, 0xFFFF], {"type": "float64", "scale": 10.0}, "不是有限的數值"),
    ],
)
def test_unusable_contents_show_the_registers(serve, words, options, reason):
    server = serve(RunningServer, {1: {"holding": {3: words}}})
    with pytest.raises(DeviceDataError, match=reason) as found:
        make(server.port, listed("T", 3, **options)).connect("T")
    assert found.value.channel == "T" and "保持暫存器 3" in found.value.reason
    assert "順序" in found.value.fix


def test_counts_outside_the_channel_are_refused(serve):
    server = serve(RunningServer, {1: {"holding": {0: [1, 0, 0, 0]}}})
    with pytest.raises(DeviceDataError, match="超出範圍"):
        make(server.port, listed("N", 0, COUNTER, type="uint64")).connect("N")


def test_no_server_and_wrong_addresses(serve):
    server = serve(ScriptedServer, lambda *_: False)
    server.stop()
    with pytest.raises(DeviceError, match="拒絕連線"):
        make(server.port, listed()).connect("AI0")
    for address in ("modbus://10.0.0.5", "10.0.0.5:99999", ""):
        found = DeviceConfig("a", "labcontrol.modbus_tcp", address, channels=(listed(),))
        assert find_problems(found, ModbusTcpDriver())


def test_a_device_that_hangs_up_at_once_is_explained(serve):
    """連線數已滿的裝置。"""
    server = serve(ScriptedServer, lambda *_: False)
    with pytest.raises(DeviceLostError, match="對方中斷了連線") as found:
        make(server.port, listed()).connect("AI0")
    assert "少數的連線" in found.value.fix


def test_default_port_is_502(monkeypatch):
    seen = []

    def record(host, port, *_):
        seen.append((host, port))
        raise ConnectionRefusedError

    monkeypatch.setattr("labcontrol.io.modbus.try_each", record)
    made = DeviceConfig("a", "labcontrol.modbus_tcp", "10.0.0.5", channels=(listed(),))
    with pytest.raises(DeviceError, match="502"):
        create_device(made, ModbusTcpDriver()).connect("AI0")
    assert seen == [("10.0.0.5", 502)]


# --- 設定 ---


@pytest.mark.parametrize(
    ("channel", "reason"),
    [
        (listed(table="coil"), "線圈只有 0 與 1"),
        (listed(kind=DIGITAL, type="int16"), "一個位元"),
        (listed(bit=3), "不使用「第幾個位元」"),
        (listed(kind=DIGITAL, table="coil", bit=3), "不使用「第幾個位元」"),
        (listed(kind=DIGITAL, table="coil", type="int32"), "不使用資料型別與順序"),
        (listed(kind=DIGITAL, table="discrete", order="cdab"), "不使用資料型別與順序"),
        (listed(kind=DIGITAL, scale=2.0), "不能設定倍率"),
        (listed(kind=COUNTER, offset=1.0), "不能設定倍率"),
        (listed(kind=COUNTER, source_unit="V"), "不能設定倍率"),
        (listed(kind=COUNTER, type="float32"), "不能使用浮點數"),
        (listed(scale=0.0), "倍率是 0"),
        (listed(address=65535, type="uint32"), "超出最後的位址 65535"),
        (listed(address=65536), "超出範圍"),
        (listed(source_unit="bar"), "不能換算"),
        (listed(unit="K", source_unit="degX"), "degX"),
        (ListedChannel(listed().spec), "沒有填寫「位址」"),
        (
            ListedChannel(ChannelSpec("Q", DIGITAL, Direction.OUTPUT), {"address": 0}),
            "目前只能讀取",
        ),
    ],
)
def test_channels_that_cannot_work_are_refused_before_connecting(channel, reason):
    (issue,) = find_problems(config(1, channel), ModbusTcpDriver())
    assert reason in issue.reason and issue.channel == channel.spec.name


def test_last_address_can_be_used(serve):
    server = serve(RunningServer, {1: {"holding": {65534: [1, 2]}}})
    assert read(server.port, listed("A", 65534, type="uint32")) == {"A": 65538.0}


def test_settings_survive_a_file(serve):
    server = serve(RunningServer, {3: {"input": {8: [0, 0x41C8]}}})
    made = config(
        server.port,
        listed("T", 8, unit="K", table="input", type="float32", order="cdab", source_unit="degC"),
        unit_id=3,
        largest=20,
    )
    again = parse_config(dump_config(made))
    assert again == made
    with create_device(again, load_drivers().get("labcontrol.modbus_tcp")).connect("T") as device:
        assert device.read().values["T"] == pytest.approx(298.15)
        assert device.verification_label() == "尚未實機驗證"


def test_there_is_no_output(serve):
    device = make(1, listed())
    assert device.watchdog is None and "只能讀取" in device.describe_watchdog()
    with pytest.raises(LabControlError):
        SafeOutputs(device, {"AI0": OutputLimit(0.0, rate=1.0)})
