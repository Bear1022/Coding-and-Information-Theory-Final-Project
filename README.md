# 基於可靠度估計之 AprilTag `tag36h11` 軟判決與錯誤–抹除解碼抗雜訊研究

**AprilTag `tag36h11` Reliability-Aware Soft-Decision & Error-and-Erasure Decoding**

- **課程**：《編碼與消息理論》期末專題
- **執行學生**：3A 熊元谷（01353014）
- **授課教授**：李晃昌

---

## 專案簡介與研究範圍

本專題針對經典視覺標記 AprilTag `tag36h11`（$n=36, d_{\min}=11$，587 組基礎碼字 × 4 種旋轉 = 2,348 組假設），在固定候選框後的**受控解碼層**條件下，系統性比較四大類解碼方法：

- **硬判決基準家族**：原版 Hard-BDD（B0, $t \le 2$）、無界硬判決（Hard-NN）、放寬硬判決（B1, $t \le 3, 4$）、對照官方 `apriltag.c` 復刻的決策邊際基準（B2a）與原生品質邊際基準（B2b）。
- **錯誤–抹除聯合解碼（B3, EAE）**：將低可靠度灰格標記為抹除 $E$、其餘錯誤記為 $S$，以 $2S + E \le T$（$T \in \{6, 8, 10\}$）進行唯一解碼。
- **軟判決家族（B4）**：搭配雙平面局部灰階模型，比較正規化分數（M1）、高斯軟判決（M2, Gaussian Soft-ML）與局部變異數加權（M3a / M3b），並在自然背景盲測中結合「品質下限＋正規化邊際」雙層拒收機制。

> **結案範圍說明**：本專題完整執行實驗 E1～E5、嚴格 0 誤報補測與單框延遲測試，刻意收尾於「固定相同候選框後的解碼層評估」，不納入真實相機端對端實拍，以避免混淆前端定框管線差異與後端解碼效能。

---

## 核心實驗總覽（E1 ～ E5）

| 實驗 | 測試情境 | 核心結論 |
| :--- | :--- | :--- |
| **E1** | 純高斯雜訊（AWGN，$-2 \sim 12\text{ dB}$） | Soft-ML 較無界 Hard-NN 於 $\mathrm{FER}=10^{-2}$ 取得約 **1.95 dB** 純軟判決增益（McNemar $p < 10^{-27}$）；均勻對比下未截斷 M1 與 M2 排名一致率 **100.00%**。 |
| **E2** | 高斯模糊（$\sigma_{\mathrm{blur}} = 0 \sim 8\text{ px}$） | 重度模糊 $\sigma = 6\text{ px}$ 時原版 $t \le 2$ 歸零、Hard-NN 剩 39.4%，M2 仍達 **96.7%**；M3a 因模糊抹平格內變異數反而產生反效果（74.8%）。 |
| **E3** | 斜向仿射光照（右緣對比衰減至 $g_{\mathrm{right}} = 0.10$） | 原版降至 21.4%，雙平面 M2 維持 **100.0%**，優於會放大暗區雜訊的 M1（99.4%）。 |
| **E4** | 局部連續遮蔽（1～8 格，中灰／純黑／純白遮罩） | 中灰遮罩下 EAE($T=6$) 於 $k \ge 7$ 歸零、EAE($T=10$) 與 M2 達 **100.0%**；純黑／純白遮罩無法觸發抹除（$\bar{E}=0$），EAE($T=10$) 退化至 85.8%～86.8%，M2 維持 99.2%～99.7% 且證實 M3a 於純色遮罩表現劣化。 |
| **E5** | COCO val2017 真實自然背景盲測（Test 2,500 張／8,247 假框＋900 退化正樣本框）＋0-FP 補測＋延遲測試 | 所有硬判決（含 $t \le 4$）與 EAE 皆達 0 誤報；驗證集凍結 0-FP 門檻盲測下，**B4-M1（99.44%）** 與 **B4-M2（99.00%）** 均守住 **0 誤報**（原版 B0 70.78%、B1 $t \le 4$ 90.22%），M3a 則漏出 2 筆誤報。單框平均耗時 B0=**22.0 µs**、B4-M2=**23.8 µs**、B4-M1=**26.8 µs**。 |

---

## 專案目錄結構

```text
.
├── README.md                  # 專案說明與環境版本鎖定
├── requirements_lock.txt      # Python 套件精確版本清單
├── data/
│   ├── upstream/              # 鎖定版本之官方 tag36h11.c 與 apriltag.c
│   └── splits/                # COCO val2017 負樣本清查與 50/50 切分清單
├── src/                       # 核心模組（碼本、模擬器、取樣、雙平面、解碼器、找框、拒收規則、統計指標）
├── tests/                     # pytest 單元測試
├── tools/                     # 負樣本清查等輔助工具
├── experiments/               # E1～E5 與補測／繪圖實驗腳本
└── results/
    ├── figures/               # 300 DPI PNG / PDF 實驗圖表
    └── tables/                # CSV / JSON 原始實驗數據與凍結門檻
```

*(註：大型負樣本圖庫 `data/negative_images/`、`.npz` 快取與 `.venv/` 皆已由 `.gitignore` 排除。)*

---

## 快速重現（Quick Start）

```powershell
# 1. 建立並啟動虛擬環境，安裝鎖定套件
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements_lock.txt

# 2. 執行單元測試
pytest -q

# 3. 依序重現實驗（E5 需先下載 COCO val2017 並解壓至 data/negative_images/）
python -m experiments.exp_awgn_baseline --mode full
python -m experiments.exp_degradations
python -m experiments.exp_false_accept
python -m experiments.exp_supplement_and_fix_figs
```

---

## 實驗環境與上游版本鎖定

- **建立日期**：2026-12-19
- **測速硬體**：Intel(R) Core(TM) i7-14650HX（Windows）
- **Python 環境**：Python 3.13.4（套件版本鎖定於 `requirements_lock.txt`）
- **官方儲存庫**：https://github.com/AprilRobotics/apriltag
- **Commit Hash**：`8948f956fe271014948eeb87f7f9bbc25646fd0a`
- **`tag36h11.c` SHA-256**：`77A7EF2352234B88F62ADA4F53BC89432689577AC77AEA45CED899DDDEE874AA`
- **`apriltag.c` SHA-256**：`6768A0E4F69E05C2FC195822D87E4F65DD22DDEBCA49BE08E1FCEE5FB0790AB9`

## 補充備註（`pupil-apriltags` 套件實查）

實查 `pupil-apriltags==1.0.4.post11` 底層程式碼確認兩項限制：`tag36h11` 容錯上限被寫死為 2 位元，且預設銳化參數 `0.25` 被誤轉為整數 `0` 導致銳化失效；因此本專題直接對照官方 `apriltag.c` 復刻基準（B0 / B2a）以確保公平比較。