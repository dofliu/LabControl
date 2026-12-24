"""效能基準程式能執行，且模型的模組數與名稱相符。不檢查耗時，因為它隨電腦與負載改變。"""

import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).parents[1] / "tools" / "benchmark.py"


@pytest.fixture(scope="module")
def benchmark():
    spec = importlib.util.spec_from_file_location("benchmark", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_case_runs(benchmark, capsys):
    assert benchmark.main(["--seconds", "0"]) == 0
    lines = capsys.readouterr().out.splitlines()
    rows = [[c.strip() for c in x.strip("|").split("|")] for x in lines if x.startswith("| ")][1:]
    assert [r[0] for r in rows] == list(benchmark.MODELS)
    assert all(len(r) == 1 + len(benchmark.SOLVERS) and float(x) > 0 for r in rows for x in r[1:])


def test_chain_has_the_stated_size(benchmark):
    for size in benchmark.SIZES:
        assert len(benchmark.chain(size).nodes) == size
    with pytest.raises(ValueError, match="模組數"):
        benchmark.chain(6)


def test_profile(benchmark, capsys):
    benchmark.profile(benchmark.MODELS["控制迴路"], "rk4", steps=5)
    assert "_outputs" in capsys.readouterr().out
