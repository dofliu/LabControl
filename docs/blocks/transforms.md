# 座標轉換

類型代號都以 `labcontrol.math.` 開頭，在模組面板的「數學」。用於馬達的三相與 d-q 軸，也可以用於平面機構與力的分量。

## 共同規則

- **維度**：逐元素計算，純量可以和任何維度一起計算；不是純量的輸入維度必須相同。
- **單位**：角度的單位是 rad；其餘的輸入單位須相同，輸出和它們相同。
- **角度的倍數** `multiple`：角度先乘以這個數。接馬達的機械角度時填**極對數**，得到電氣角度。只填角度本身時用預設的 1。
- 沒有用到的輸出不會提醒，只要用了其中一個。
- 可以[轉成控制板的程式](../USER_GUIDE.md#產生控制器程式)。控制板使用單精度，角度一直累加時準確度會下降：1000 rad 時最多約差 3e-05 rad，再乘以角度的倍數。長時間轉動時，在送進控制器之前先以[餘數](math.md#數學函數-function)把角度限制在一圈內。

## 座標旋轉 `rotation`

同一個平面向量，在固定座標與旋轉座標中的分量互換。角度 θ 是旋轉座標的 x 軸相對於固定座標的 x 軸，逆時針為正。

- 旋轉座標到固定座標：`x2 = x1 cos θ − y1 sin θ`，`y2 = x1 sin θ + y1 cos θ`
- 固定座標到旋轉座標：`x2 = x1 cos θ + y1 sin θ`，`y2 = −x1 sin θ + y1 cos θ`

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `direction` | 方向 | `to_fixed` | `to_fixed` 旋轉座標到固定座標，`to_rotating` 固定座標到旋轉座標 |
| `multiple` | 角度的倍數 | 1 | 見共同規則 |

| 埠 | 內容 |
|---|---|
| 輸入 `x1`、`y1` | 向量的分量，標示 `x`、`y` |
| 輸入 `angle` | 角度（rad），標示 `θ` |
| 輸出 `x2`、`y2` | 換算後的分量，標示 `x`、`y` |

換成長度與方向時，使用[數學函數](math.md#數學函數-function)的 `hypot` 與 `atan2`。

## 三相轉 d-q `abc_to_dq`

把三相的電壓或電流換成跟著轉子旋轉的 d-q 軸分量（Clarke 與 Park 轉換）。b 相落後 a 相 120°，c 相再落後 120°。角度是 0 時，d 軸對齊 a 相；q 軸超前 d 軸 90°。

- `α = (2a − b − c) / 3`，`β = (b − c) / √3`
- `d = α cos θ + β sin θ`，`q = −α sin θ + β cos θ`，`零序 = (a + b + c) / 3`

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `multiple` | 角度的倍數 | 1 | 接馬達的機械角度時填極對數 |

| 埠 | 內容 |
|---|---|
| 輸入 `a`、`b`、`c` | 各相的數值 |
| 輸入 `angle` | 角度（rad），標示 `θ` |
| 輸出 `d`、`q` | d 軸與 q 軸的分量 |
| 輸出 `zero` | 零序，標示 `0`；三相的和是 0 時為 0 |

- **係數是振幅不變**：平衡的三相，`√(d² + q²)` 等於相的**峰值**，不是有效值。因此功率是 `1.5 × (vd id + vq iq) + 3 × 零序電壓 × 零序電流`。其他軟體可能使用功率不變的係數，數值相差 `√1.5` 倍，比較前要先確認。
- 有些資料讓 q 軸對齊 a 相，角度相差 90°。
- 角度接 0 時，輸出就是固定的 α、β 分量。

## d-q 轉三相 `dq_to_abc`

`abc_to_dq` 的反向，使用相同的角度與倍數時可以換回原來的數值。

- `α = d cos θ − q sin θ`，`β = d sin θ + q cos θ`
- `a = α + 零序`，`b = −α / 2 + (√3 / 2) β + 零序`，`c = −α / 2 − (√3 / 2) β + 零序`

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `multiple` | 角度的倍數 | 1 | 接馬達的機械角度時填極對數 |

| 埠 | 內容 |
|---|---|
| 輸入 `d`、`q` | d 軸與 q 軸的分量 |
| 輸入 `zero` | 零序，標示 `0`；可以不接，視為 0 |
| 輸入 `angle` | 角度（rad），標示 `θ` |
| 輸出 `a`、`b`、`c` | 各相的數值 |

## 例子

振幅 10 V、50 Hz 的三相電壓，超前 30°。以相同轉速旋轉的座標觀察時是固定的數值：`d = 10 cos 30° = 8.66 V`，`q = 10 sin 30° = 5 V`。

```python
from math import pi

from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
angle = model.add(
    "labcontrol.sources.ramp", "電氣角度", {"slope": Quantity(2 * pi * 50, "rad/s")}
)
to_dq = model.add("labcontrol.math.abc_to_dq", "三相轉 d-q")
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 3})
for k, name in enumerate("abc"):
    wave = {
        "amplitude": Quantity(10, "V"),
        "frequency": Quantity(50, "Hz"),
        "phase": Quantity(90 + 30 - 120 * k, "deg"),  # 正弦提前 90° 是餘弦
    }
    phase = model.add("labcontrol.sources.sine", f"{name} 相", wave)
    model.connect((phase, "y"), (to_dq, name))
    if name == "a":
        model.connect((phase, "y"), (scope, "u1"))
model.connect((angle, "y"), (to_dq, "angle"))
model.connect((to_dq, "d"), (scope, "u2"))
model.connect((to_dq, "q"), (scope, "u3"))

with Simulation(compile_model(model), step="0.002") as simulation:
    simulation.run("0.006")
record = simulation.result["紀錄"]
for t, a, d, q in zip(record.time, *(s.values for s in record.series), strict=True):
    print(f"{t * 1000:.0f} ms：a = {a:5.2f} V，d = {d:.2f} V，q = {q:.2f} V")
```

輸出：

```text
0 ms：a =  8.66 V，d = 8.66 V，q = 5.00 V
2 ms：a =  4.07 V，d = 8.66 V，q = 5.00 V
4 ms：a = -2.08 V，d = 8.66 V，q = 5.00 V
6 ms：a = -7.43 V，d = 8.66 V，q = 5.00 V
```
