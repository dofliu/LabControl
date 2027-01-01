"""內建模組的說明文件：與規格一致，例子可以執行。新增模組類別時把它加入 ``DOCS``。"""

import contextlib
import io
import re
from pathlib import Path

import pytest

from labcontrol.blocks import (
    actuators,
    continuous,
    control,
    custom,
    discrete,
    electrical,
    encoder,
    fluid,
    hardware,
    imu,
    linkage,
    logic,
    math_ops,
    mechanical,
    motors,
    nonlinear,
    output,
    pendulum,
    pneumatic,
    sensors,
    signal_processing,
    sources,
    thermal,
    transducers,
    transforms,
    transmission,
)
from labcontrol.blocks.library import BUILTIN_BLOCKS
from labcontrol.core.hierarchy import STRUCTURE

ROOT = Path(__file__).parents[1] / "docs"
DOCS = {
    "sources.md": sources.BLOCKS,
    "math.md": math_ops.BLOCKS,
    "transforms.md": transforms.BLOCKS,
    "logic.md": logic.BLOCKS,
    "continuous.md": continuous.BLOCKS,
    "discrete.md": discrete.BLOCKS,
    "nonlinear.md": nonlinear.BLOCKS,
    "output.md": output.BLOCKS,
    "control.md": control.BLOCKS,
    "signal.md": signal_processing.BLOCKS,
    "actuators.md": actuators.BLOCKS,
    "sensors.md": sensors.BLOCKS,
    "encoder.md": encoder.BLOCKS,
    "imu.md": imu.BLOCKS,
    "transducers.md": transducers.BLOCKS,
    "mechanical.md": mechanical.BLOCKS,
    "transmission.md": transmission.BLOCKS,
    "linkage.md": linkage.BLOCKS,
    "pendulum.md": pendulum.BLOCKS,
    "electrical.md": electrical.BLOCKS,
    "motors.md": motors.BLOCKS,
    "fluid.md": fluid.BLOCKS,
    "pneumatic.md": pneumatic.BLOCKS,
    "thermal.md": thermal.BLOCKS,
    "custom.md": custom.BLOCKS,
    "hardware.md": hardware.BLOCKS,
}
# 子系統的模組屬於模型的結構，不在模組庫中。
PAGES = {**DOCS, "subsystem.md": tuple(STRUCTURE.values())}


def test_every_builtin_block_is_documented_and_listed():
    assert [b for blocks in DOCS.values() for b in blocks] == list(BUILTIN_BLOCKS)
    listed = re.findall(r"^\| [^|]+ \| \[([^]]+)\]\(blocks/(\S+)\) \| 完成 \|",
                        (ROOT / "MODULES.md").read_text("utf-8"), re.M)  # fmt: skip
    assert listed == [(b.spec.label, name) for name, blocks in DOCS.items() for b in blocks]
    structure = re.findall(r"^\| \[([^]]+)\]\(blocks/subsystem\.md\) \| 完成 \|",
                           (ROOT / "MODULES.md").read_text("utf-8"), re.M)  # fmt: skip
    assert structure == [b.spec.label for b in STRUCTURE.values()]


@pytest.mark.parametrize("name", PAGES)
def test_documentation_lists_every_block_and_parameter(name):
    text = (ROOT / "blocks" / name).read_text("utf-8")
    sections = dict(re.findall(r"^## [^`\n]+ `(\w+)`\n(.*?)(?=^## )", text, re.M | re.S))
    specs = {b.spec.type_id.rsplit(".", 1)[1]: b.spec for b in PAGES[name]}
    assert set(sections) == set(specs)
    for key, spec in specs.items():
        table = sections[key].split("\n### ")[0]  # 小節中的表格不是參數
        documented = re.findall(r"^\| `(\w+)` \| ([^|]+?) \|", table, re.M)
        assert documented == [(p.name, p.label) for p in spec.params]


@pytest.mark.parametrize("name", PAGES)
def test_documented_example_prints_what_it_says(name):
    text = (ROOT / "blocks" / name).read_text("utf-8")
    found = re.findall(r"```python\n(.*?)```(?:(?!```).)*?```text\n(.*?)```", text, re.S)
    assert found
    for code, expected in found:
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(compile(code, name, "exec"), {})
        assert printed.getvalue() == expected
