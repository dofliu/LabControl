# 馬達

類型代號以 `labcontrol.motors.` 開頭，在模組面板的「電氣與馬達」。目前有直流馬達、步進馬達與永磁同步馬達。

## 共同規則

- **馬達本身就是一個[慣量](mechanical.md#慣量-inertia)**：輸入力矩，輸出角速度與角度。[傳動](transmission.md)、[滑塊曲柄](linkage.md)與扭轉彈簧的接法和慣量相同，不必再接一個慣量。
- **負載的慣量**剛性地裝在軸上時，加到「轉子慣量」；經過傳動時由傳動算出折算慣量，接到 `added`。
- **力矩的正負號**：負載力矩用「－」，阻擋正轉的負載是正值。
- **直流馬達的電流**以流入馬達為正；負值是發電，送回驅動器與電源。永磁同步馬達見該節。
- 不能[轉成控制板的程式](../USER_GUIDE.md#產生控制器程式)：它是受控體，不是控制器。
- 預設值只是方便開始的數值，不是特定產品的規格，也**沒有和實體比對**。

## 直流馬達 `dc_motor`

永磁式的有刷直流馬達，磁場固定。

- `電感 × 電流的變化率 = 端電壓 − 電阻 × 電流 − K × 角速度`
- `(轉子慣量 + 折算慣量) × 角加速度 = K × 電流 + 各個力矩的總和 − 摩擦力矩`

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `resistance` | 電樞電阻 | 2 Ω | 必須大於 0，包含電刷與導線 |
| `inductance` | 電樞電感 | 0.001 H | 必須大於 0；可以輸入 `0.6 mH` |
| `constant` | 馬達常數 | 0.05 N·m/A | `K`，必須大於 0；力矩常數或反電動勢常數，填其中一個，見下方 |
| `inertia` | 轉子慣量 | 5e-05 kg·m² | 必須大於 0；可以輸入 `500 g*cm**2` |
| `signs` | 正負號 | `-` | 每個力矩一個 `+` 或 `-`，最多 32 個；沒有力矩的輸入時留空 |
| `initial_angle` | 初始角度 | 0 rad | |
| `initial_speed` | 初始角速度 | 0 rad/s | 可以輸入 `3000 rpm` |
| `initial_current` | 初始電流 | 0 A | |
| `acceleration` | 輸出角加速度 | 否 | 開啟後多一個輸出 `acceleration` |
| `viscous` | 黏滯係數 | 0 N·m·s/rad | 和轉速成正比的摩擦力矩 |
| `static` | 靜摩擦力矩 | 0 N·m | 開始轉動所需的力矩；不可小於動摩擦力矩 |
| `kinetic` | 動摩擦力矩 | 0 N·m | 轉動時和轉速無關的摩擦力矩，例如電刷與軸承 |
| `outside` | 外加的摩擦力矩的輸入 | 否 | 開啟後多一個輸入 `friction`，用於傳動的損失與煞車 |
| `heat` | 輸出發熱功率 | 否 | 開啟後多一個輸出 `power` |

| 埠 | 內容 |
|---|---|
| 輸入 `v` | 端電壓（V），標示 `V`；接 [H 橋](electrical.md#h-橋-h_bridge)、電源或控制器，必須連接 |
| 輸入 `t1`、`t2`… | 力矩（N·m），標示 `T−` 或 `T+`，個數由正負號決定，都必須連接 |
| 輸入 `added` | 折算慣量（kg·m²），標示 `J`；可以不接，視為 0 |
| 輸入 `friction` | 外加的摩擦力矩（N·m），標示 `Tf`，選用；有的時候必須連接 |
| 輸出 `w`、`angle` | 角速度（rad/s）、角度（rad）；角度會一直累加 |
| 輸出 `i` | 電流（A） |
| 輸出 `acceleration` | 角加速度（rad/s²），選用；同一時刻受力矩影響，不受電壓影響 |
| 輸出 `power` | 電樞電阻的發熱功率 `R i²`（W），選用，不含摩擦的發熱 |

摩擦、停住與起動的規則和[慣量的摩擦](mechanical.md#摩擦)相同。

### 由資料手冊填入參數

| 資料手冊的項目 | 換算 |
|---|---|
| 力矩常數 `N·m/A`、`mN·m/A` | 直接填入 `constant` |
| 反電動勢常數 `V/krpm`、`mV/rpm` | 直接填入 `constant`，例如 `5 V/krpm`；和力矩常數是同一個數值，不必兩個都填 |
| 轉速常數 `Kv`（rpm/V） | 填它的倒數，例如 200 rpm/V 是 `0.005 V/rpm` |
| 堵轉電流 | `電阻 = 電壓 / 堵轉電流`，沒有列出電阻時使用 |
| 無載電流 | `動摩擦力矩 ≈ K × 無載電流`（黏滯係數填 0 時）；靜摩擦沒有資料時填相同的值 |
| 機械時間常數 `τm` | `轉子慣量 = τm K² / R`，沒有列出慣量時使用 |

沒有列出力矩常數時，可以由無載轉速計算：`K = (電壓 − 電阻 × 無載電流) / 無載角速度`。附減速機的馬達，列出的轉速與力矩常是減速後的輸出軸，填入前要先確認。

### 手算檢查

沒有黏滯摩擦時：

- 穩態電流 `(負載力矩 + 動摩擦力矩) / K`，穩態角速度 `(電壓 − 電阻 × 電流) / K`。
- 堵轉電流 `電壓 / 電阻`，堵轉力矩 `K × 堵轉電流`。由靜止直接加上電壓時，電流會接近堵轉電流，選擇電源與驅動器時要注意。
- 電氣時間常數 `L / R`，機械時間常數 `J R / K²`（`J` 包含折算慣量）。

### 使用時注意

- **步長**：定步長應明顯小於電氣時間常數 `L / R`，預設值是 0.5 ms，因此步長可以用 0.1 ms。模擬設定預設的 10 ms 會發散。電感很小而機構很慢時，使用變步長的 `radau`。
- **端電壓 0 V 是兩端短路**，馬達會煞車，不是斷電後滑行。沒有「開路」的狀態，需要時用[慣量](mechanical.md#慣量-inertia)表示。
- **線性化**：馬達轉動時角度一直增加，沒有平衡點，工作點請選「模擬到某個時刻」；也可以由轉速 0 的平衡點開始。有乾摩擦時的說明見[慣量的摩擦](mechanical.md#摩擦)。
- 執行中可以調整所有的數值，電流與轉速不會跳變。
- 沒有包含：電阻與磁鐵隨溫度的變化（溫度上升時電阻增加、`K` 下降）、電刷的固定壓降、鐵損、磁飽和、換向的漣波與齒槽力矩，也沒有電流與溫度的限制，結果超過額定值時須自行判斷。
- 有刷但磁場由線圈產生（他激、並激、串激）的馬達沒有包含。無刷馬達使用[永磁同步馬達](#永磁同步馬達-pmsm)；只需要平均的轉速與電流時，也可以用直流的等效參數近似。

## 步進馬達 `stepper`

兩相的步進馬達（混合式或永磁式），由電流固定的驅動器推動。沒有位置感測器：轉子被磁場拉往命令的位置，負載太大或加速太快時跟不上，就會失步。

- `磁場的力矩 = 保持力矩 × 電流比例 × sin(90° × (命令 − 角度 / 步距角))`，命令與角度以整步計算
- `(轉子慣量 + 折算慣量) × 角加速度 = 磁場的力矩 + 各個力矩的總和 − 摩擦力矩`

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `step_angle` | 步距角 | 1.8° | 一個整步的角度，必須大於 0；可以輸入 `0.9 deg`。不是微步的角度 |
| `microsteps` | 每步的微步數 | 1 | 1 到 1024 的整數；1 是整步，2 是半步 |
| `holding` | 保持力矩 | 0.4 N·m | 額定電流下靜止時能承受的最大力矩，必須大於 0；可以輸入 `40 N*cm` |
| `inertia` | 轉子慣量 | 5.4e-06 kg·m² | 必須大於 0；可以輸入 `54 g*cm**2` |
| `signs` | 正負號 | `-` | 每個力矩一個 `+` 或 `-`，最多 32 個；沒有力矩的輸入時留空 |
| `initial_angle` | 初始角度 | 0 rad | 驅動器由最接近這個角度的微步開始 |
| `initial_speed` | 初始角速度 | 0 rad/s | |
| `acceleration` | 輸出角加速度 | 否 | 開啟後多一個輸出 `acceleration` |
| `viscous` | 黏滯係數 | 0.001 N·m·s/rad | 和轉速成正比的摩擦力矩；填 0 時每一步的振盪不會衰減 |
| `static` | 靜摩擦力矩 | 0 N·m | 開始轉動所需的力矩；不可小於動摩擦力矩 |
| `kinetic` | 動摩擦力矩 | 0 N·m | 轉動時和轉速無關的摩擦力矩 |
| `outside` | 外加的摩擦力矩的輸入 | 否 | 開啟後多一個輸入 `friction`，用於傳動的損失與煞車 |
| `torque` | 輸出磁場的力矩 | 否 | 開啟後多一個輸出 `torque` |

| 埠 | 內容 |
|---|---|
| 輸入 `steps` | 步數命令，標示 `步`，必須連接。以**整步**計算，由 0 開始的累計值，可以有小數與負值 |
| 輸入 `current` | 電流比例，標示 `I`；驅動器的電流除以額定電流，不可小於 0。可以不接，視為 1；0 是沒有通電 |
| 輸入 `t1`、`t2`… | 力矩（N·m），標示 `T−` 或 `T+`，個數由正負號決定，都必須連接 |
| 輸入 `added` | 折算慣量（kg·m²），標示 `J`；可以不接，視為 0 |
| 輸入 `friction` | 外加的摩擦力矩（N·m），標示 `Tf`，選用；有的時候必須連接 |
| 輸出 `w`、`angle` | 角速度（rad/s）、角度（rad）；角度會一直累加 |
| 輸出 `lost` | 失步數（整步），標示 `失步`，見下方 |
| 輸出 `acceleration` | 角加速度（rad/s²），選用；同一時刻受力矩與電流比例影響 |
| 輸出 `torque` | 磁場的力矩（N·m），標示 `T`，選用；和保持力矩比較，可以看出離失步還有多少 |

### 命令

- 命令是**位置**，不是脈波。以固定的步率轉動時接[斜坡](sources.md)，斜率是每秒的整步數；轉速是 `步率 × 步距角`。
- 驅動器取最接近的微步。微步數 16 時，命令 1.03 步是 16/16 步。
- 驅動器收到的是微步脈波時，`整步數 = 脈波數 / 微步數`。
- 目標位置先經過梯形的速度規劃（例如由[積分](continuous.md)速度得到）再接到命令，才能到達較高的轉速。

### 失步

磁場每 4 個整步重複一次。轉子落後超過 2 步時，會被拉往另一個平衡位置，之後的位置就差 4 步的倍數。

- `lost` 是命令減去轉子所屬的平衡位置，因此是 4 的倍數；正值是轉子在命令的負方向。**停下後不是 0，就是位置已經錯了**，之後的命令不會修正。
- 失步的過程中，轉子可能只差幾步就追上，也可能停在原處振盪，或被負載推著一直轉。
- 命令在一瞬間改變很多步時，轉子只到最近的平衡位置：由 0 直接改成 100 步，轉子不動，失步數是 100。
- 常見的原因：負載加上加速所需的力矩超過保持力矩、起動的步率太高、折算慣量太大，以及步率接近自然頻率（共振）。

### 手算檢查

`N = 90° / 步距角`，1.8° 的馬達是 50。

- 負載 `T` 使轉子落後 `asin(T / 保持力矩) / N`；負載是保持力矩的一半時，1.8° 的馬達落後 0.6°。負載**突然**加上時會先衝過頭，不到保持力矩就可能失步。
- 小幅振盪的頻率 `sqrt(N × 保持力矩 / J) / 2π`，`J` 包含折算慣量。預設值是 306 Hz。
- 靜摩擦 `Ts` 使小於 `asin(Ts / 保持力矩) / 90°` 步的命令沒有動作，因此微步數增加不代表準確度增加。

### 使用時注意

- **沒有包含高轉速時力矩的下降。** 實際的驅動器受電源電壓與線圈電感限制，轉速提高後電流不足，力矩明顯小於保持力矩。模型在高轉速時會過於樂觀；請對照資料手冊的力矩與轉速曲線，把該轉速的力矩除以保持力矩，接到 `current`。
- **黏滯係數**影響振盪與能不能起動，資料手冊通常沒有列出。可以由量測的衰減計算：每個週期的振幅剩下 `r` 倍時，`黏滯係數 = 2 J f × ln(1/r)`。實際的阻尼大部分來自線圈與驅動器，會隨電流與轉速改變。
- 沒有包含不通電時的定位力矩（可以用靜摩擦近似）、步距角的誤差、微步的非線性、磁飽和、發熱與電流的上升時間。五相與三相的步進馬達每個週期的步數不同，不能使用。
- **步長**：定步長應明顯小於振盪的週期，預設值約 3.3 ms，步長可以用 0.05 ms；同時要小於兩個微步的間隔，否則會略過微步。定步長最多晚一步讀到命令。變步長會停在每一次換步的時刻，步率很高時較慢。
- **線性化**：命令是一格一格改變的，斜率是 0；由負載到角度可以線性化。
- 步距角與微步數在執行中不能調整，其餘的數值可以。

## 永磁同步馬達 `pmsm`

轉子是永久磁鐵的三相馬達，包含無刷直流馬達。使用跟著轉子旋轉的 d-q 軸：d 軸在磁鐵的方向，q 軸超前 90°（電氣角）。穩態時電壓與電流都是固定的數值，不必模擬三相的弦波。

`ωe = 極對數 × 角速度`：

- `Ld × id 的變化率 = vd − R id + ωe Lq iq`
- `Lq × iq 的變化率 = vq − R iq − ωe (Ld id + 磁鏈)`
- `電磁力矩 = 1.5 × 極對數 × (磁鏈 × iq + (Ld − Lq) × id × iq)`
- `(轉子慣量 + 折算慣量) × 角加速度 = 電磁力矩 + 各個力矩的總和 − 摩擦力矩`

| 參數 | 名稱 | 預設 | 說明 |
|---|---|---|---|
| `resistance` | 相電阻 | 0.5 Ω | 必須大於 0；兩條線之間量到的一半 |
| `ld` | d 軸電感 | 0.001 H | 必須大於 0；兩條線之間量到的一半，見下方 |
| `lq` | q 軸電感 | 0.001 H | 必須大於 0；磁鐵貼在轉子表面的馬達和 d 軸相同 |
| `flux` | 磁鏈 | 0.01 Wb | 必須大於 0；磁鐵在一相產生的磁通鏈，是峰值，也就是 V·s/rad（電氣角） |
| `pole_pairs` | 極對數 | 4 | 正整數，磁極數的一半；執行中不能調整 |
| `inertia` | 轉子慣量 | 3e-05 kg·m² | 必須大於 0；可以輸入 `300 g*cm**2` |
| `signs` | 正負號 | `-` | 每個力矩一個 `+` 或 `-`，最多 32 個；沒有力矩的輸入時留空 |
| `initial_angle` | 初始角度 | 0 rad | 機械角度；0 時 d 軸對齊 a 相 |
| `initial_speed` | 初始角速度 | 0 rad/s | 可以輸入 `3000 rpm` |
| `initial_id` | 初始 d 軸電流 | 0 A | |
| `initial_iq` | 初始 q 軸電流 | 0 A | |
| `acceleration` | 輸出角加速度 | 否 | 開啟後多一個輸出 `acceleration` |
| `viscous` | 黏滯係數 | 0 N·m·s/rad | 和轉速成正比的摩擦力矩 |
| `static` | 靜摩擦力矩 | 0 N·m | 開始轉動所需的力矩；不可小於動摩擦力矩 |
| `kinetic` | 動摩擦力矩 | 0 N·m | 轉動時和轉速無關的摩擦力矩 |
| `outside` | 外加的摩擦力矩的輸入 | 否 | 開啟後多一個輸入 `friction`，用於傳動的損失與煞車 |
| `heat` | 輸出發熱功率 | 否 | 開啟後多一個輸出 `power` |
| `torque` | 輸出電磁力矩 | 否 | 開啟後多一個輸出 `torque` |

| 埠 | 內容 |
|---|---|
| 輸入 `vd`、`vq` | d 軸與 q 軸的電壓（V），標示 `Vd`、`Vq`，必須連接 |
| 輸入 `t1`、`t2`… | 力矩（N·m），標示 `T−` 或 `T+`，個數由正負號決定，都必須連接 |
| 輸入 `added` | 折算慣量（kg·m²），標示 `J`；可以不接，視為 0 |
| 輸入 `friction` | 外加的摩擦力矩（N·m），標示 `Tf`，選用；有的時候必須連接 |
| 輸出 `w`、`angle` | 機械的角速度（rad/s）、角度（rad）；角度會一直累加 |
| 輸出 `id`、`iq` | d 軸與 q 軸的電流（A）；`√(id² + iq²)` 是相電流的峰值 |
| 輸出 `acceleration` | 角加速度（rad/s²），選用；同一時刻受力矩影響，不受電壓影響 |
| 輸出 `power` | 三相線圈的發熱功率 `1.5 R (id² + iq²)`（W），選用 |
| 輸出 `torque` | 電磁力矩（N·m），標示 `T`，選用；還沒有扣除摩擦 |

摩擦、停住與起動的規則和[慣量的摩擦](mechanical.md#摩擦)相同。

### 接上三相的電壓

電壓以三相表示時，經過[三相轉 d-q](transforms.md)：`angle` 接馬達的角度，`multiple` 填極對數。要看三相的電流時，把 `id`、`iq` 與角度接到 [d-q 轉三相](transforms.md)。馬達的角度是狀態，接成一圈不會形成代數迴路。

直接接上固定頻率的三相電壓時，由靜止多半無法起動，或在同步轉速附近振盪；這是同步馬達的特性，不是計算錯誤。

### 由資料手冊填入參數

d-q 軸的數值是相的**峰值**，資料手冊常用有效值與**兩條線之間**的數值，換算如下（`p` 是極對數，星形接線；三角形接線由兩條線之間的數值換算，等效的結果相同）。

| 資料手冊的項目 | 換算 |
|---|---|
| 線間電阻、線間電感 | 除以 2；凸極馬達的線間電感隨角度改變，最小與最大值的一半是 `Ld` 與 `Lq` |
| 力矩常數，電流是相的峰值 | `磁鏈 = 力矩常數 / (1.5 p)` |
| 力矩常數，電流是相的有效值 | `磁鏈 = 力矩常數 / (1.5 √2 p)` |
| 反電動勢常數，線間的峰值 | `磁鏈 = 常數 / (√3 p)`，常數先換成 V·s/rad |
| 反電動勢常數，線間的有效值 | `磁鏈 = √2 × 常數 / (√3 p)` |
| 無刷馬達的 `Kv`（rpm/V） | `磁鏈 ≈ 60 / (2π √3 p Kv)`；假設電壓是線間的峰值，各廠商的定義不同，只能作為估計 |

### 手算檢查

穩態時（電流不變）：

- `vd = R id − ωe Lq iq`，`vq = R iq + ωe (Ld id + 磁鏈)`
- 電功率 `1.5 (vd id + vq iq)` 等於發熱功率加上 `電磁力矩 × 角速度`
- `id = 0` 時，力矩是 `1.5 p × 磁鏈 × iq`；預設值是 0.06 N·m/A
- 相電壓的峰值 `√(vd² + vq²)` 不能超過驅動器的能力：直流電源電壓 `Vdc` 時，弦波 PWM 是 `Vdc / 2`，空間向量調變是 `Vdc / √3`。**模型不會限制它**，須自行檢查，或在控制器設定上下限。

### 使用時注意

- **平均值模型**：電壓是 PWM 週期的平均值，不模擬切換的漣波，也沒有死區時間。反電動勢視為弦波；梯形波的無刷馬達以六步方式驅動時的力矩漣波沒有包含。
- **步長**：定步長應明顯小於電氣時間常數 `L / R`（預設值是 2 ms）與電氣角度轉一弧度的時間 `1 / ωe`，預設值可以用 0.1 ms。
- **不能斷電滑行**：`vd = vq = 0` 是三相短路，馬達會煞車。
- **弱磁**：負的 `id` 降低需要的電壓，可以到達較高的轉速，但實際的磁鐵可能因此去磁，模型不會檢查。
- 沒有包含：磁飽和（電感隨電流改變）、鐵損、溫度對電阻與磁鐵的影響、齒槽力矩，以及電流與溫度的限制。
- 線性化的說明和直流馬達相同：轉動時角度一直增加，工作點請選「模擬到某個時刻」。

## 例子

### 直流馬達

24 V 直接加在馬達上，0.5 秒時加上 0.1 N·m 的負載。摩擦力矩 0.005 N·m 需要 0.1 A，因此無載轉速是 `(24 − 0.2) / 0.05 = 476 rad/s`；加上負載後電流是 2.1 A，轉速是 `(24 − 4.2) / 0.05 = 396 rad/s`。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
volts = model.add("labcontrol.sources.constant", "電壓", {"value": Quantity(24, "V")})
load = model.add(
    "labcontrol.sources.step",
    "負載",
    {"final_value": Quantity(0.1, "N*m"), "step_time": 0.5},
)
motor = model.add(
    "labcontrol.motors.dc_motor",
    "馬達",
    {
        "resistance": 2,
        "inductance": Quantity(1, "mH"),
        "constant": Quantity(50, "mN*m/A"),
        "inertia": Quantity(500, "g*cm**2"),
        "static": 0.005,
        "kinetic": 0.005,
        "heat": True,
    },
)
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 3})
model.connect((volts, "y"), (motor, "v"))
model.connect((load, "y"), (motor, "t1"))
for i, name in enumerate(("w", "i", "power"), 1):
    model.connect((motor, name), (scope, f"u{i}"))

with Simulation(compile_model(model), step="0.0001") as simulation:
    simulation.run("1")
record = simulation.result["紀錄"]
before = record.time.searchsorted(0.5) - 1
for text, series in zip(("轉速", "電流", "發熱功率"), record.series, strict=True):
    v = series.values
    print(f"{text}：最大 {v.max():.1f}，無載 {v[before]:.1f}，有載 {v[-1]:.1f} {series.unit}")
```

輸出：

```text
轉速：最大 476.0，無載 476.0，有載 396.0 rad/s
電流：最大 11.5，無載 0.1，有載 2.1 A
發熱功率：最大 264.1，無載 0.0，有載 8.8 W
```

### 步進馬達

馬達帶動 5e-5 kg·m² 的慣量與 0.05 N·m 的負載，由靜止直接以固定的步率轉 100 步（半圈）。每秒 500 步可以到達；每秒 1000 步跟不上，失步後被負載往回推。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation


def run(rate):
    model = Model(load_library())
    ramp = model.add("labcontrol.sources.ramp", "步率", {"slope": rate})
    limit = model.add("labcontrol.nonlinear.saturation", "目標", {"lower": 0, "upper": 100})
    load = model.add("labcontrol.sources.constant", "負載", {"value": Quantity(0.05, "N*m")})
    wheel = model.add("labcontrol.sources.constant", "慣量", {"value": Quantity(5e-5, "kg*m**2")})
    motor = model.add(
        "labcontrol.motors.stepper",
        "馬達",
        {
            "step_angle": Quantity(1.8, "deg"),
            "holding": Quantity(40, "N*cm"),
            "inertia": Quantity(54, "g*cm**2"),
            "viscous": 0.002,
        },
    )
    scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 2})
    model.connect((ramp, "y"), (limit, "u"))
    model.connect((limit, "y"), (motor, "steps"))
    model.connect((load, "y"), (motor, "t1"))
    model.connect((wheel, "y"), (motor, "added"))
    model.connect((motor, "angle"), (scope, "u1"))
    model.connect((motor, "lost"), (scope, "u2"))
    with Simulation(compile_model(model), step="0.00005") as simulation:
        simulation.run("0.6")
    angle, lost = (s.values[-1] for s in simulation.result["紀錄"].series)
    print(f"每秒 {rate} 步：角度 {angle * 57.29578:.1f}°，失步 {lost:.0f} 步")


run(500)
run(1000)
```

輸出：

```text
每秒 500 步：角度 179.9°，失步 0 步
每秒 1000 步：角度 -797.4°，失步 544 步
```

### 永磁同步馬達

最常見的控制方式：外層由轉速決定 `iq` 的目標，內層讓 `id` 維持 0、`iq` 跟隨目標。電流控制器取 `kp = 2000 L`、`ki = 2000 R`。0.2 秒時加上 0.3 N·m 的負載，需要 `iq = 0.3 / 0.06 = 5 A`。

轉速 200 rad/s 時 `ωe = 800`，手算的電壓是 `vd = −800 × 0.001 × 5 = −4 V`，`vq = 0.5 × 5 + 800 × 0.01 = 10.5 V`。

```python
from labcontrol.blocks.library import load_library
from labcontrol.core.model import Model
from labcontrol.core.units import Quantity
from labcontrol.engine.compiler import compile_model
from labcontrol.engine.simulation import Simulation

model = Model(load_library())
target = model.add(
    "labcontrol.sources.constant", "目標轉速", {"value": Quantity(200, "rad/s")}
)
zero = model.add("labcontrol.sources.constant", "id 目標", {"value": Quantity(0, "A")})
load = model.add(
    "labcontrol.sources.step",
    "負載",
    {"final_value": Quantity(0.3, "N*m"), "step_time": 0.2},
)
limits = {"limit": "both", "lower": -10, "upper": 10}
speed = model.add("labcontrol.control.pid", "轉速控制", {"kp": 0.1, "ki": 4, **limits})
current = {"kp": 2, "ki": 1000, "limit": "both", "lower": -14, "upper": 14}
d_axis = model.add("labcontrol.control.pid", "d 軸電流控制", current)
q_axis = model.add("labcontrol.control.pid", "q 軸電流控制", current)
motor = model.add("labcontrol.motors.pmsm", "馬達", {"torque": True})
phases = model.add("labcontrol.math.dq_to_abc", "三相電流", {"multiple": 4})
scope = model.add("labcontrol.output.scope", "紀錄", {"inputs": 6})
for source, sink in (
    ((target, "y"), (speed, "setpoint")),
    ((motor, "w"), (speed, "measurement")),
    ((zero, "y"), (d_axis, "setpoint")),
    ((motor, "id"), (d_axis, "measurement")),
    ((speed, "y"), (q_axis, "setpoint")),
    ((motor, "iq"), (q_axis, "measurement")),
    ((d_axis, "y"), (motor, "vd")),
    ((q_axis, "y"), (motor, "vq")),
    ((load, "y"), (motor, "t1")),
    ((motor, "id"), (phases, "d")),
    ((motor, "iq"), (phases, "q")),
    ((motor, "angle"), (phases, "angle")),
    ((motor, "w"), (scope, "u1")),
    ((motor, "iq"), (scope, "u2")),
    ((motor, "torque"), (scope, "u3")),
    ((d_axis, "y"), (scope, "u4")),
    ((q_axis, "y"), (scope, "u5")),
    ((phases, "a"), (scope, "u6")),
):
    model.connect(source, sink)

with Simulation(compile_model(model), step="0.0001") as simulation:
    simulation.run("0.6")
record = simulation.result["紀錄"]
w, iq, torque, vd, vq, a = (s.values for s in record.series)
loaded = record.time >= 0.2
print(f"轉速：加負載後最低 {w[loaded].min():.1f}，最後 {w[-1]:.1f} rad/s")
print(f"最後 iq = {iq[-1]:.2f} A，力矩 {torque[-1]:.3f} N·m，vd = {vd[-1]:.2f} V，vq = {vq[-1]:.2f} V")
print(f"a 相電流：最後 0.1 秒的峰值 {abs(a[record.time > 0.5]).max():.2f} A")
```

輸出：

```text
轉速：加負載後最低 161.6，最後 200.0 rad/s
最後 iq = 5.00 A，力矩 0.300 N·m，vd = -4.00 V，vq = 10.50 V
a 相電流：最後 0.1 秒的峰值 5.00 A
```
