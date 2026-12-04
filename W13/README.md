# W13 模組 II：探索式分析（EDA）

| 檔案 | 內容 |
|---|---|
| `ba_teaching_log.md` | 教 AI 商業分析師 Mia 的紀錄：教了 3 個變數、4 次覆述檢查、她 2 次錯誤洞察與我的修正、逐回合紀錄 |
| `eda_report.md` | 整體分佈與不平衡、25–35 歲族群、公平性風險（AGE、MARITAL_STATUS、缺值機制）、PAY_0／BILL_AMT1／AGE 與違約的關聯（含信賴區間與檢定）、期間限制、擋件試算 |
| `business_hypotheses.md` | 2 個連回壞帳率的洞察、2 個「如果…那麼…」可驗證假設（含驗證資料、方法、預期結果、推翻條件） |
| `eda.py` | 產生報告中所有數字、檢定和圖的腳本 |
| `verify_independent.py` | 獨立複核：只用 csv 標準庫，從原始 credit-dirty.csv 重做排除，核對關鍵數字 |
| `figures/` | `fig1_pay0_default_rate.png`、`fig2_age_band_counts.png`、`fig3_missing_vs_default.png` |

## 重跑
```bash
cd W13
python eda.py
python verify_independent.py ../W12/credit-dirty.csv
```
- `eda.py` 的輸入是 `../W12/credit-clean.csv`，也就是課程指定的基準：原始 credit-dirty.csv 排除 ID 空白與重複後的 190 列（由 `W12/clean_credit_data.py` 產生）。
- `verify_independent.py` 需要原始 `credit-dirty.csv`（依 QA 規定不放進 repo，用課程提供的檔案）。
- 需要 pandas、numpy、scipy、matplotlib；沒有隨機步驟，不連網。
- 核對：兩支程式印出的 190 列、47 違約、49 有效年齡、14 人在 25–35 歲，以及各分組的違約數／件數應該完全一致。

## 尚未驗證／限制
- 兩個商業假設都是從這 190 列探索出來的；文中的檢定只是探索性證據，必須用另一批申請資料驗證。
- 資料只來自台北時間 2024-01-02 單一批次（signup_at 有值的 140 列）。
- 這份資料的違約率 24.74% 是件數比例，全行壞帳率 3.4% 是金額比例，換算方式待 Claire 確認；目前實際核准率也還未知。
