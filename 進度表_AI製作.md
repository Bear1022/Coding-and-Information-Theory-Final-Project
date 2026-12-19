
---

# 📘 AprilTag 可靠度導向解碼專題：V2.4 最終分階段詳細操作手冊

### 全專題研究假設總表（H1 ～ H5）
| 假設 | 研究問題（待實驗驗證，不預先假設成立） | 所屬階段 |
| :---: | :--- | :---: |
| **H1** | 固定正確幾何與相同觀測下，Gaussian Soft-ML 相較 Hard-NN 與 Hard-BDD ($t=2$) 在解碼正確率上帶來多少編碼增益與拒絕代價？ | Level 1 |
| **H2** | 在相同驗證集校準、相同目標誤接受率（Iso-FAR）下，Soft-ML 是否仍優於強力硬判決基準 B2？ | Level 2B |
| **H3** | 不同可靠度估計方式（M1 正規化分數、M2 Plug-in Gaussian ML、M3 局部變異數加權）在非均勻對比與退化下如何影響解碼與誤接受？ | Level 2A / 2B |
| **H4** | 對低可靠度位元進行錯誤–抹除聯合解碼（EAE, B3）是否較純硬判決更能處理局部模糊或遮蔽？ | Level 2A / 2B |
| **H5** | 在多相機、多場景、多尺寸與真實自然背景下，改善是否穩定並能轉化為端對端效益？ | Level 3 |

---

# Stage 0｜Windows + VS Code 環境建置與版本鎖定
> ⏱️ **約 30～45 分鐘（所有階段共用前置，做一次即可）**

## 0.1 要準備的東西
1. **Python 3.10 ～ 3.12**（Windows 確認方式：`Win + R` $\to$ `cmd` $\to$ 輸入 `python --version`）。
2. **VS Code**（左側 Extensions 安裝 Microsoft 官方 **`Python`** 擴充套件）。
3. **Git for Windows**（用來取得官方原始碼並鎖定 Commit Hash）。

## 0.2 前處理步驟
1. **建立無中文、無空白的專案目錄**（例：`D:\apriltag_ecc_project`）：
   ```text
   apriltag_ecc_project/
   ├── README.md              # 記錄 commit hash、套件版本、pupil-apriltags binding 檢查結果
   ├── data/
   │   └── upstream/          # 放鎖定版本的官方 tag36h11.c 與 apriltag.c
   ├── src/                   # 核心模組
   ├── tests/                 # pytest 單元測試
   ├── experiments/           # 各階段實驗腳本
   ├── tools/                 # Level 2 輔助腳本（角點標註、背景清查）
   └── results/
       ├── figures/           # 300 DPI PNG / PDF 圖表
       └── tables/            # CSV 實驗數據表
   ```
2. **在 VS Code 建虛擬環境並裝套件**：
   * `File` $\to$ `Open Folder` 開啟專案 $\to$ `Ctrl + ~` 開啟終端機（右上角切換為 **Command Prompt (`cmd`)** 避開 PowerShell 權限報錯）。
   * 執行：
     ```bat
     python -m venv .venv
     .venv\Scripts\activate.bat
     python -m pip install --upgrade pip
     pip install numpy scipy matplotlib opencv-contrib-python pytest pupil-apriltags
     ```
   * `Ctrl + Shift + P` $\to$ `Python: Select Interpreter` $\to$ 選取 `.venv\Scripts\python.exe`。
3. **下載並鎖定官方 AprilTag C 原始碼**：
   ```bat
   git clone https://github.com/AprilRobotics/apriltag.git temp_apriltag
   cd temp_apriltag
   git rev-parse HEAD
   ```
   * 將印出的 40 碼 Commit Hash 記錄於 `README.md`。
   * 複製 `temp_apriltag\tag36h11.c` 與 `temp_apriltag\apriltag.c` 至 `data\upstream\`，刪除 `temp_apriltag`。
   * 執行 `pip freeze > requirements_lock.txt` 鎖定環境版本。
4. **【V2.4 必做核對】檢查實際安裝的 `pupil-apriltags` Python binding 行為**：
   * 打開 `.venv\Lib\site-packages\pupil_apriltags\bindings.py`，實際核對並將以下三項寫入 `README.md`：
     1. 安裝的 `pupil-apriltags` 版本號。
     2. `apriltag_detector_add_family_bits` 對 `tag36h11` 傳入的 `bits_corrected`（目前已知該 wrapper 固定傳入 `2`）。
     3. `decode_sharpening` 賦值方式（目前已知部分版本寫成 `int(self.params["decode_sharpening"])`，會使傳入 `0.25` 截斷為 `0`！）。

---

# Stage 1｜Level 1：課堂基礎必做（獨立完整交付版）
> 🎯 **回答 H1 與理論命題**：在相同的 AWGN 通道、碼本與固定幾何下，拆解「$t\le 2$ 有界拒絕代價」與「保留灰階軟資訊之純解碼增益」，並以實驗驗證 Model 1 / Model 2 在均勻對比下的排序等價性。

## 1.1 本階段要準備的東西
* **僅需 Stage 0 環境與 `data\upstream\tag36h11.c`**。
* ❌ 不需下載任何外部資料集，也不需使用印表機或 Webcam。

## 1.2 本階段的前處理（碼本解析、雙座標定義與 100% 官方對齊驗證）

### Step 1-P1：解析官方碼本（`src/codebook.py`）
* 直接從 `data\upstream\tag36h11.c` 解析（**嚴禁假設 6×6 Row-major！**）：
  * `ncodes = 587`、`nbits = 36`、`width_at_border = 8`、`total_width = 10`。
  * `codedata[587]`（64-bit 無號整數，僅使用最低 36 bits）。
  * `bit_x[36]` 與 `bit_y[36]`（四個旋轉對應三角形 bit-coordinate 群組，每組 9 bits，座標範圍 `1..6`）。
* **嚴格固定位元索引與極性**：
  * `bit_index = i`（$i = 0 \dots 35$）為跨模組唯一索引；`i = 0` 對應 36-bit 碼字最高位（bit 35）、`i = 35` 對應最低位（bit 0），與官方 `(rcode << 1) | bit` 完全一致。
  * 極性固定：`1` = 白色、`0` = 黑色。

### Step 1-P2：實作官方 9-bit 循環旋轉並展開 2,348 假設
* 使用經核對與官方 `apriltag.c` 相同之 36-bit 循環左移 9 bits：
  $$R_{90}(w) = \big((w \ll 9) \mid (w \gg 27)\big) \mathbin{\&} (2^{36} - 1)$$
* 對 587 個原始碼字各自旋轉 `rot = 0, 1, 2, 3`，展開為 2,348 個完整假設 $h = (\text{ID}, \text{rot})$，產出 `hyp_codes_u64 (2348,)`、`hyp_bits (2348, 36)`、`hyp_id (2348,)`、`hyp_rot (2348,)`。

### Step 1-P3：明確分離兩套座標系，建置渲染器與取樣器（`src/simulator.py` & `src/sampler.py`）
> 🚨 **【V2.4 關鍵防錯】渲染座標與取樣座標嚴格分開定義，並只透過 `bit_index` 對接！**

1. **座標系 A — 完整 10×10 渲染畫布（`simulator.py` 用）**：
   * 建一個 $10 \times 10$ 的 `float64` 網格 `canvas`：
     * 外圍白邊：NumPy 索引 `0` 與 `9`（全填 $\mu_1$）。
     * 內圈黑框：NumPy 索引 `1` 與 `8`（全填 $\mu_0$）。
     * 內部 6×6 資料區：NumPy 索引 `2..7`！寫入公式為：
       * 在完整 10×10 畫布上：**`canvas[bit_y[i] + 1, bit_x[i] + 1] = pixel_value`**
       * 若先切出中央 6×6 子陣列 `data = canvas[2:8, 2:8]`：**`data[bit_y[i] - 1, bit_x[i] - 1] = pixel_value`**
   * 將 10×10 畫布以最近鄰放大 $S$ 倍（例 $S = 10 \implies 100 \times 100$ px `float64` 圖）。此時 **8×8 黑框外緣的四個角點**位於畫布網格座標 `(1, 1), (9, 1), (9, 9), (1, 9)` $\to$ 放大後的連續像素座標 `(10.0, 10.0), (90.0, 10.0), (90.0, 90.0), (10.0, 90.0)`（或依像素中心約定扣除 0.5 並在測試中驗證零偏移）。
2. **座標系 B — 8×8 黑框外緣 Canonical Quad 座標（`sampler.py` 用）**：
   * 黑框外緣定義為 $[0, 8] \times [0, 8]$（四角點 `(0,0), (8,0), (8,8), (0,8)`）。
   * 建立 Canonical $[0, 8]^2 \to$ 影像 `(x, y)` 的 Homography，針對每個 `i = 0..35`，於：
     $$(x_i, y_i) = \big(bit\_x[i] + 0.5,\; bit\_y[i] + 0.5\big)$$
     進行雙線性插值取樣（明確區分 OpenCV `(x, y)` 與 NumPy `[row, col]`），回傳長度 36 的 `float64` 向量 `y`。
   * *(核對一下：`bit_x=1, bit_y=1` 在 10×10 畫布是 `canvas[2, 2]`，放大 10 倍佔 `[20, 30)` 中心為 `25.0`；而 Canonical `(1.5, 1.5)` 乘以 10 加起點偏移 `10.0` 正好也是 `25.0`，完全精準對齊！)*

### Step 1-P4：必過單元測試（`tests/test_codebook.py` & `tests/test_sampler.py`）
> 🚨 **未全部綠燈（`pytest` 100% PASS），禁止進入實驗！**
1. 驗證 587 個原始碼字唯一，且每個碼字皆 `code >> 36 == 0`。
2. 驗證 `bit_x`、`bit_y` 各 36 個元素、全落在 `1..6`、36 個座標互不重複。
3. 驗證 2,348 個 `(ID, rot)` 假設全部唯一；程式直接計算全部兩兩漢明距離，實際印出並斷言 $d_{\text{rot}} = 11$。
4. **【V2.4 API 修正】官方 `pupil-apriltags` 全對齊測試**：
   * 將我們渲染的無雜訊 10×10 標籤（建議抽測 $\ge 50$ 個 ID × 4 種旋轉，或全體 587 × 4 幾秒跑完），轉為 `uint8` 丟給 `pupil-apriltags` 解碼。
   * 驗證 `detection.tag_id` 與設定 ID 100% 一致，且**透過 `detection.corners`（角點 0→1 向量方向）或 `detection.homography` 推導出的旋轉方向**與真實 `rot` 100% 一致（注意：`Detection` 物件**沒有** `.rotation` 屬性！）。
5. 驗證 `sampler.py` 對每個 `(ID, rot)` 抽出的 36 個灰階值減去門檻 $\tau$ 後，其 **signed observation 正負號**與 `hyp_bits` 100% 逐位元吻合。

---

## 1.3 本階段超詳細實驗步驟

### 實驗 E1：Hard vs. Soft — 分離「解碼增益」與「有界接受代價」（`experiments/exp_awgn_baseline.py`）

1. **通道與自適應 Monte Carlo 設定（V2.4 統計強化）**：
   * 均勻黑白設定：$\mu_0 = 50.0$、$\mu_1 = 210.0$ $\implies$ $\tau = 130.0$、$A = 80.0$。
   * 掃描工作點：$\text{SNR}_{\text{cell}} \in \{-2, 0, 2, 4, 6, 8, 10, 12\}$ dB，對應雜訊標準差：
     $$\sigma = \frac{\mu_1 - \mu_0}{2 \cdot 10^{\text{SNR}_{\text{cell}}/20}}$$
   * **樣本規模（兩段跑法）**：
     * **快速除錯版**：每點 `1,000` 筆（幾秒跑完確認程式無 bug）。
     * **正式報告版（自適應 Monte Carlo）**：每個 SNR 點固定 `rng = np.random.default_rng(42 + idx)`，採批次跑（每次 1,000 筆），設定**最小基本量 `10,000` 筆**，並持續累積直到「Soft-ML 累積達 **100 次失敗事件**」或「達到安全上限 `100,000` 筆」（在 $\text{FER} \approx 10^{-2}$ 處具穩定統計精度，若達上限零失敗則誠實註記上界！）。
   * **灰階截斷設定**：主圖以「未截斷純高斯通道 $y_j = \mu_{c_j} + n_j$」驗證理論通道模型；另跑一組「`[0, 255]` 感測器截斷版」於報告中附註飽和差異。

2. **Paired Monte Carlo 三組必要解碼器 ＋ 命題驗證組**：
   * **同一筆 `(ID, rot)` 與完全同一組雜訊實現 `n`**，同步輸入：
     * **E1-A｜Hard-BDD ($t=2$)**：硬切 $\hat{v}_j = \mathbb{I}(y_j \ge 130)$，找最小漢明距離 $d_1$；若 $d_1 \le 2$ 且唯一 $\to$ 接受，否則拒絕。
     * **E1-B｜Hard-NN (Unbounded)**：硬切後永遠輸出漢明距離最小假設（無拒絕，$P_{\text{reject}} = 0$；代表硬判決觀測資訊下之 ML 基準）。
     * **E1-C｜Gaussian Soft-ML (Unbounded, Model 2)**：最小化 $D_2(c) = \sum_{j=0}^{35} \frac{(y_j - \mu_{c_j})^2}{2\sigma^2}$（無拒絕，$P_{\text{reject}} = 0$；代表保留類比觀測下之 ML 基準）。
     * **E1-D｜未截斷 Model 1（供命題驗證）**：$r_j = (y_j - \tau)/A$（不設 clipping），最小化 $D_1(c) = \sum_{j:\hat{v}_j \neq c_j} |r_j|$。

3. **必算統計與顯著性檢定（`src/metrics.py`）**：
   對每個 SNR 輸出 `results/tables/e1_awgn_summary.csv`：
   * `BER`（36 格硬判決平均誤碼率）。
   * `P(Correct)`（ID 與方向皆對）、`P(Wrong)`（錯 ID **或** 錯方向）、`P(Reject)`、`FER_failure = P(Wrong) + P(Reject)`，每點附 95% 信賴區間（Wilson interval）。
   * **Paired 比較與 McNemar 檢定（V2.4 新增）**：記錄每個 SNR 下 2×2 配對表（兩者皆對、Soft 對 Hard-NN 錯 $n_{10}$、Hard-NN 對 Soft 錯 $n_{01}$、兩者皆錯），以 `scipy.stats` 計算 **McNemar test p-value** 與「配對錯誤率差 $p_{\text{Hard-NN}} - p_{\text{Soft}}$」的 95% 信賴區間！
   * **Model 1 vs. Model 2 命題驗證**：計算 **Ranking Agreement**（E1-C 與 E1-D 選出相同最佳假設之比例，純未截斷高斯下應達 **100%**）。

4. **繪製 Level 1 四張核心圖表（300 DPI PNG + PDF）**：
   * **Fig 1a**：`BER vs. SNR_cell (dB)`。
   * **Fig 1b**：`FER_failure vs. SNR_cell (dB)`（對數 Y 軸，畫出 **E1-A / E1-B / E1-C** 與誤差棒，並在副圖拆出 E1-A 的 `P(Wrong)` 與 `P(Reject)`；明確標註「E1-A vs. E1-B = $t\le 2$ 拒絕代價」與「E1-B vs. E1-C = 純軟判決解碼增益」）。
   * **Fig 1c**：`Model 1 vs. Model 2 Ranking Agreement vs. SNR_cell`（驗證數學命題）。
   * **Fig 1d**：單張視覺化示例（原圖 $\to$ 加噪圖 $\to$ 依 `(bit_x, bit_y)` scatter 還原的 6×6 硬錯位圖 vs. 6×6 連續可靠度熱圖 $\to$ 標註三種解碼器輸出）。

## 1.4 🏁 Level 1 安全停止點
做到此處即完成一份**邏輯嚴謹、統計具檢定力、可完全重現的三學分課堂基礎專題**（含 6 章報告與 10 分鐘簡報）。若時間緊迫，可在此收尾結案，絕不勉強硬撐！

---

# Stage 2｜Level 2：高分延伸（分成 2A / 2B / 2C 三塊獨立積木）
> 💡 **原則**：Level 1 全部跑通後，依剩餘時間依序選做 `2A → 2B → 2C`，每做完一塊都能獨立收尾寫進報告！

---

## 積木 2A｜雙平面灰階模型、H3 可靠度消融、H4 抹除解碼與單因子退化

### 2A.1 要準備的東西
* 僅需 Level 1 之環境與程式碼（尚不需下載外部大資料集或實拍）。

### 2A.2 前處理與模組建置
1. **建置雙平面灰階模型（`src/graymodel.py`）**：
   * 於 Canonical $[0, 8]^2$ 取內圈黑框 28 格中心（$\mathcal{B}_0$）與外圍白邊 36 格中心（$\mathcal{B}_1$，先濾掉落在影像邊界外之座標）。
   * **【V2.4 幾何條件檢查】**：擬合 $\mu_0(x,y) = a_0 x + b_0 y + c_0$ 與 $\mu_1(x,y) = a_1 x + b_1 y + c_1$ 前，分別檢查 $\mathcal{B}_0$、$\mathcal{B}_1$ 有效點數是否 **$\ge 3$ 且非共線**（檢查設計矩陣 `[x, y, 1]` 之 `np.linalg.matrix_rank == 3` 且條件數合理）；若白邊被裁切導致不足以擬合平面，則直接拒絕候選或走明確定義之常數均值 fallback，並記錄 `plane_fallback_flag` 觸發比例！
   * 計算每格局部 $\tau_j, A_j$、$A_j^{\text{safe}} = \max(A_j, A_{\min})$（若 $A_j < A_{\min}$ 或 $A_j \le 0$ 設低品質旗標）及 **Border-residual noise estimate** $\hat{\sigma}_{\text{border}}^2 = \max(\sigma_{\min}^2, \frac{\sum e_i^2}{N_{\text{valid}} - 6})$。
2. **擴充 `sampler.py` 支援格內子像素取樣**：
   * 每格避開外圍 20% 邊界，於中央取 $3\times 3$ 雙線性插值子像素，輸出格均值 $y_j$ 與格內樣本變異數 $s_{\text{cell},j}^2$。
3. **實作 H3 四組可靠度模型**：
   * **M1（Normalized Soft Score + Clipping）**：$r_j = \operatorname{clip}((y_j-\tau_j)/A_j^{\text{safe}}, -r_{\max}, r_{\max})$（啟發式分數）。
   * **M2（Plug-in Gaussian ML）**：$D_2(c) = \sum_j \frac{(y_j - \mu_{c_j,j})^2}{2\hat{\sigma}^2}$（區分固定 $\sigma$ 與自適應 $\hat{\sigma}_{\text{border}}$；記住單一全域 $\sigma$ 不改排名，僅影響分數尺度與後續 2B 的接受門檻）。
   * **M3a（局部變異數啟發式加權）**：$\hat{\sigma}_j^2 = \max\left(\sigma_{\min}^2, \hat{\sigma}_{\text{border}}^2 + \alpha \min(s_{\text{cell},j}^2, \sigma_{\max}^2)\right)$，代入異質變異數 $D_{\text{het}}(c) = \sum_j \frac{(y_j - \mu_{c_j,j})^2}{2\hat{\sigma}_j^2}$。
   * **（選做）M3b**：純以 $1/\hat{\sigma}_j^2$ 加權硬判決錯位格點，檢驗改善究竟來自灰階差還是局部變異數。
4. **實作 B3 錯誤–抹除聯合解碼（`src/eae_decoder.py`，驗證 H4）**：
   * 抹除集合 $\mathcal{E} = \{j : |r_j| < \gamma_e\}$，$E = |\mathcal{E}|$。
   * 對全部 2,348 筆假設計算非抹除區錯誤數 $S(c) = \sum_{j \notin \mathcal{E}} \mathbb{1}[\hat{v}_j \neq c_j]$。
   * 篩選滿足 $2S(c) + E \le T_{\text{EA}}$ 之候選（測試保守門檻 $T_{\text{EA}} \in \{6, 8, 10\}$，$10 = d_{\min}-1$ 為理論唯一解碼界）。
   * **強制唯一性檢查**：僅當 `len(valid_candidates) == 1` 才接受，並分別統計 0 個、1 個、$\ge 2$ 個候選比例。

### 2A.3 詳細實驗步驟（`experiments/exp_degradations.py` — 嚴格單因子測試）
1. **實驗 E2（高斯模糊）**：固定幾何 100×100 px 標籤（含微小底噪），掃描 `cv2.GaussianBlur` 之 $\sigma_{\text{blur}} \in \{0, 1, 2, 3, 4, 5, 6\}$ px，每點 1,000 筆（paired），比較 Hard-BDD ($t=2$)、Hard-NN、B3 (EAE)、B4 (M1/M2/M3a)。
2. **實驗 E3（【V2.4 核心修正】非均勻對比與仿射光照梯度 — 測試 M1 vs. M2 分歧！）**：
   * 採用真實可改變局部對比度的**仿射光照模型**：
     $$Y_j = b(x_j, y_j) + g(x_j, y_j) X_j + n_j$$
     其中 $b(x,y)$ 為空間亮度偏移、**$g(x,y)$ 為空間照明增益**（例如由左側 $g=1.0$ 線性衰減至右側 $g=0.25$），使局部黑白對比半振幅 $A_j = g_j \frac{\mu_1-\mu_0}{2}$ 真正隨格點位置變化！
   * 掃描增益衰減梯度強度與噪聲，同時繪製 **Conditional Decode Rate 曲線**與 **M1 vs. M2 Ranking Agreement 曲線**（觀察兩者如何因 $A_j$ 不均而真正分歧！）。
3. **實驗 E4（局部 2D 遮蔽 — 驗證 H4 與檢驗 M3a 反例）**：
   * 在 6×6 資料區隨機覆蓋相鄰 $k \in \{1..8\}$ 格，分別測試三種遮罩強度：① **中灰（$\approx \tau$）**、② **純黑（$\mu_0$）**、③ **純白（$\mu_1$）**。
   * 比較 B0、Hard-NN、B3 (EAE)、B4 (M1/M2/M3a)，並特別檢查「純白均勻遮罩時 $s_{\text{cell}}^2 \approx 0$」是否使 M3a 表現反而不如 M2（誠實記錄負面消融結果！）。

### 2A.4 🏁 積木 2A 安全停止點
做到此處已完成 **H1、H3、H4** 全部單因子退化驗證與消融表，即可直接撰寫高分期末報告！

---

## 積木 2B｜自然背景誤接受（FAR）、強力基準 B2 與 Iso-FAR ROC（驗證 H2）

### 2B.1 要準備的東西
1. **真實自然背景負樣本圖片集**：下載 **COCO val2017**（5,000 張，約 800 MB，解壓縮至 `data/negative_images/`；時間緊可固定 `seed=42` 先取 1,000–2,000 張多元室內外照片）。
2. **獨立退化正樣本集**：以獨立隨機種子產生或準備 `pos_val` 與 `pos_test`（嚴禁正負樣本跨 Val/Test 洩漏）。

### 2B.2 前處理步驟
1. **Step 2B-P1｜負樣本標記污染清查（`tools/audit_negatives.py`）**：
   * 以官方 `pupil-apriltags` 掃描全部負樣本，凡觸發偵測或疑似含 fiducial 標記者人工抽查並剔除，寫入 `data/splits/audit_log.json`。
2. **Step 2B-P2｜圖片層級 50/50 固定切分**：
   * 以「圖片 ID」用 `seed=42` 切出 `neg_val_images.json` 與 `neg_test_images.json`（確保無近重複圖跨集）。
3. **Step 2B-P3｜可控 Python OpenCV Quad Proposer（`src/quad_proposer.py`）**：
   * 固定參數流程：灰階 `float64` $\to$ `cv2.adaptiveThreshold` $\to$ `cv2.findContours` $\to$ `cv2.approxPolyDP` 篩選凸四邊形（固定面積與長寬比門檻）$\to$ **【V2.4 角點規則】先以外積強制統一順時針排序，再固定角點 0 起始規則（例如取最接近左上象限／$x+y$ 最小頂點為角點 0）** $\to$ **IoU > 0.7 之 NMS 去重**。
   * 對 `neg_val`、`neg_test` 跑完並預存成 `.npz` 快取（記錄 `image_id`, `corners`, `y_36`, `border_pixels`, `cell_vars`），確保 B0～B4 讀取完全一致之候選輸入！
4. **Step 2B-P4｜實作兩組強力硬判決基準（B2a / B2b）與 B4 兩層接受規則（`src/acceptance.py`）**：
   * **B2a（Official AprilTag `decision_margin` 完整復刻）**：照鎖定版 `data/upstream/apriltag.c` 完整實作（局部灰階模型去閾值 `v` $\to$ `sharpen()` 並記錄所採 sharpening 係數 `0.25` vs. `0.0` $\to$ 初始化 `white_score_count = 1, black_score_count = 1` $\to$ 正負累加 $\to$ `min(white_score/w_cnt, black_score/b_cnt)`）。
   * **B2b（本研究自訂 normalized margin）**：明確區別於 B2a，不混為同一指標。
   * **B4 兩層接受規則**：
     * **Layer 1（觀測品質下限）**：對比合格（$A_j \ge A_{\min}$）、雙平面有效（非共線檢查通過）、品質統計達標。
     * **Layer 2（候選可信度）**：於 Val 集測試最佳分數上限 $D_1 \le \tau_D$ 與 Raw Margin $\Delta_{\text{raw}} = D_2 - D_1$ / Normalized Margin $\Delta_{\text{norm}} = \frac{D_2 - D_1}{D_1 + \epsilon}$，並分開紀錄 **ID-level margin** 與 **ID+orientation-level margin**。

### 2B.3 詳細實驗步驟（`experiments/exp_false_accept.py`）
1. **Validation 集統一門檻校準（嚴禁觸碰 Test 集！）**：
   * 在 `pos_val + neg_val` 上，以**完全相同程序**為 B2a、B2b、B3 $(\gamma_e, T_{\text{EA}})$、B4 (M1/M2/M3a) 尋找符合目標 `Micro Per-Quad FAR | Q_Python` 工作點（先看 **$10^{-2}$**，資料支撐再看 **$10^{-3}$**，僅在獨立群聚與樣本數支撐時報 $10^{-4}$）之最佳門檻，存成 `val_thresholds.json` 凍結。
2. **Held-out Test 集單次盲測**：
   * 讀取凍結門檻對 `pos_test + neg_test` 執行單次盲測，分別報告三種負樣本指標（明確標註 `| Q_Python`，不冒稱官方 C99 FPR）：
     * **Micro Per-Quad FAR**
     * **Macro Per-Image FAR**（註明零候選圖之處理規則）
     * **Per-Image Any-False-Accept Rate**
3. **群聚統計信賴區間**：
   * 執行 **Image-level Cluster Bootstrap（1,000 次以圖片為單位重抽樣）** 算出 Micro/Macro FAR 與 Recall 的 95% CI。
   * 若遇零誤接受，額外附註獨立假設下之 exact binomial / Poisson 95% 單側上界並註明群聚限制。
4. **輸出圖表與失敗案例分析**：
   * **ROC 曲線（對數 X 軸）**、**Iso-FAR 比較表（含 95% CI）**，並截取 4～6 個觸發誤接受的自然背景方塊做失敗分析（例如格狀磁磚、鍵盤、窗框）。

### 2B.4 🏁 積木 2B 安全停止點
做到這裡已完成 H1～H4 全部模擬與自然背景誤報分析，是一份極具說服力的完整研究報告！

---

## 積木 2C｜實拍三層幾何驗證 ＋ Webcam 即時 Demo（用上你的印表機與 Webcam！）

### 2C.1 要準備的東西
1. **實體列印標籤**：用 `simulator.py` 輸出 4～6 個不同 ID 的高清 `tag36h11` 圖片（白紙黑墨、**四周保留至少 1 格純白邊**、貼在硬紙板上保持平整，量好實體黑框邊長如 `10.0 cm`）。
2. **Webcam / 手機**：測試 Windows OpenCV `cv2.VideoCapture(0)` 可正常擷取畫面。

### 2C.2 前處理步驟
1. **錄製 4 組實拍短片（每組 100–150 幀，720p）**：① 漸遠低對比、② 手持輕度模糊、③ 檯燈斜打光、④ 紙片遮住 2–4 格。（以「整段影片／場景」作為獨立序列單位，嚴禁同段影片相鄰影格跨 Val/Test！）。
2. **錄製 1 段 2 分鐘無標籤空景影片**：緩慢掃過書桌、磁磚、窗框、書架（測真實 **FP/min**）。
3. **建立 Oracle Quad 標註集（`tools/annotate_quads.py`）**：從 4 組短片均勻抽取 50～80 張退化影格，用滑鼠精確點擊 8×8 黑框四個外角點（依固定順時針起始順序對齊真實方向），存入 `data/oracle_quads.json`。

### 2C.3 詳細實驗步驟（`experiments/exp_real_e2e.py` & `live_webcam_demo.py`）
1. **三層幾何條件分別評估（嚴格分開報告！）**：
   * **層級 1｜Oracle Quad**：餵入人工標記 4 角點，純測真實相機像素下 B0～B4 之 `Conditional Decode Rate` $P(D \mid Q_{\text{oracle}})$。
   * **層級 2｜Controlled Python Quad Proposer**：依 $P(\text{End-to-End}) = P(Q)\cdot P(D\mid Q)$ 分開報告 **Quad Recall $P(Q)$**、**Conditional Decode Rate $P(D\mid Q)$**、**End-to-End Recall**、單框解碼耗時（ms/quad）與空景 **FP/min**。
   * **層級 3｜外部系統參考（`pupil-apriltags`）**：同批影片跑官方套件（**明確記錄版本號、`bits_corrected = 2` 及實際 `decode_sharpening` 行為**），作為完整外部偵測器系統參考線（不宣稱與自製 Proposer 吃相同候選框）。
2. **即時 Webcam 並排展示（`live_webcam_demo.py`）**：
   * 同一個 Python Quad Proposer 輸出分左右畫面：左跑 Hard（B0/B2）、右跑 Soft-ML（B4）＋角落疊加 6×6 可靠度熱圖；預錄 15 秒影片防上台設備突發狀況！

---

# Stage 3｜Level 3：大專生研究計畫延伸（期末後視實驗結果決定是否啟動）

## 3.1 額外準備的東西
* 至少 2 種不同相機（Webcam + 手機／工業相機）、3 種實體列印尺寸（5 / 10 / 20 cm）、多元室內外場域、指導教授確認。

## 3.2 前處理與進階研究步驟
1. **正式資料集與標註品管**：建立書面標註規範、抽樣 10% 做重複標註計算角點像素誤差 RMSE、定義 Quad 匹配 IoU 門檻與完整 metadata manifest。
2. **挑選 1～2 個進階方向深挖（皆為待驗證研究方向）**：
   * **方向 A**：顯式建模「$H_0$ 非標籤背景 vs. $H_1$ 合法標籤」之校準拒絕決策器。
   * **方向 B（V2.4 校準修正）**：可靠度校準度研究——**先於 Validation Set 對各模型分數做 Probability Calibration（如 Logistic / Platt Scaling 或 Isotonic Regression 映成機率 $\hat{p}_j \in [0, 1]$），再於獨立 Test Set 計算 Brier Score 與繪製 Reliability Calibration Curve**（絕不直接拿未校準的 $r_j$ 算 Brier Score！）。
   * **方向 C**：通道模型失配診斷——在真實模糊與遮蔽資料上計算 $36 \times 36$ 位元錯誤相關矩陣，定量界定獨立高斯假設的失效邊界。
3. **完整文獻脈絡**：將 Related Work 組織為 `Hard-decision visual decoding (AprilTag 1/2/3, ArUco) → Soft-decision visual decoding (如 ReMark 單像素標記以 L1 軟比對降錯 60%、DeepTag 以 CNN 預測軟機率) → Reliability-aware Gaussian & selective decoding`，清楚區分系統與感測模型差異。

---

# Stage 4｜Level 4：論文候選品質檢核（暫留白，絕不預先承諾結果）
等 Level 2～3 數據出來後，依實際證據核對以下 6 條門檻再決定是否寫論文：
1. 是否確立具體未被解決的研究缺口？
2. 是否與公平強力基準（含精確復刻之 B2a 與同類方法）完成統計顯著比較？
3. 是否具備多相機、多場景、多尺寸與大型自然背景群聚測試集？
4. 所有門檻與統計設計是否全程事先固定、Test 集零調參？
5. 是否具跨資料域／跨 tag family（如 `tagStandard41h12`）泛化分析與誠實失效邊界？
6. 是否對照「Oracle vs. Python Quad vs. Iso-FAR vs. End-to-End」產生實質可重現之新知識？

---

## 🎯 下一步行動

現在所有規格與勘誤都已經 **100% 定案封板（V2.4）**，完全不用再改企畫書了！

你可以直接開始做 **Stage 0（建立資料夾、開 VS Code 裝套件、下載鎖定 `tag36h11.c`）**。
等你環境建好（或者現在就想先拿到第一個模組的程式碼），直接跟我說一聲：
* **「開始寫 Level 1 Step 1-P1：`codebook.py` 和 `test_codebook.py`」**

我就照 V2.2/V2.4 協作紀律，**每次只給你一個乾淨、可獨立執行 `pytest` 驗收的模組**，一路帶你穩穩把 Level 1 綠燈破關！