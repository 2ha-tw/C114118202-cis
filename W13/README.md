# W13 模組 II：探索式分析（EDA）

| 檔案 | 內容 |
|---|---|
| `ba_teaching_log.md` | 教 AI 商業分析師 Mia 的紀錄：教了哪些變數、覆述檢查、它的錯誤洞察與我的修正 |
| `eda_report.md` | 整體分佈、25–35 歲族群、公平性風險、PAY_0 / BILL_AMT1 與違約的關聯 |
| `business_hypotheses.md` | 兩個洞察與兩個可驗證的商業假設 |
| `eda.py` | 產生上面所有數字和圖的腳本 |
| `figures/` | `fig1_pay0_default_rate.png`、`fig2_age_band_counts.png` |

## 重跑
```bash
cd W13
python eda.py
```
- 輸入：`../W12/credit-clean.csv`，也就是課程指定的基準：原始 credit-dirty.csv 排除 ID 空白與重複後的 190 列（由 `W12/clean_credit_data.py` 產生）。
- 需要 pandas、numpy、matplotlib；沒有隨機步驟，不連網。
- 核對：終端機印出的每個數字都能對到三份報告裡的分子／分母。

## 尚未驗證
- 兩個商業假設都是從這 190 列探索出來的，需要另一批申請資料驗證。
- 這份資料的違約率（24.74%）和全行壞帳率（3.4%）定義不同，換算方式待 Claire 確認。
