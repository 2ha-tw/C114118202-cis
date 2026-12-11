# W14 模組 III：特徵工程與變更

| 檔案 | 內容 |
|---|---|
| `change_impact_analysis.md` | CR001 三項變更的影響分析（範疇、時程、成本、風險、已完成成果）、三個方案的比較與採用的替代方案、立場衝突與取捨 |
| `feature_decision_log.md` | 每個特徵留下或剔除的理由與依據來源、訓練模擬紀錄、本機資料檢查、代理變數檢查、可解釋性、追溯到 W13 的對照 |
| `feature_check.py` | 產生特徵決策紀錄裡所有本機數字的腳本 |

最終使用的特徵：`PAY_0, BILL_AMT1`

## 重跑
```bash
cd W14
python feature_check.py
```
- 輸入是 `../W12/credit-clean.csv`（190 列）。
- random seed：42（固定值，`RANDOM_SEED = 42`）。
- 需要 pandas、numpy、scipy、scikit-learn；不連網。
- 訓練模擬的 AUC 來自課程網站的工具，這支程式重現不了；兩邊的數字在文件裡分開記錄。

## 尚未驗證／限制
- 本週資料沒有 collection_flag 欄位，剔除它的依據是 Leo、Ethan 的說法和訓練模擬，不是我自己的資料檢查。
- 最終特徵的模擬驗證 AUC 是 0.541，合規但效能不足，不能直接上線；替代方案（申請日前的歷史催收紀錄）還在等 Claire 和風控長回覆。
- 工時是我自己的估計，Alex 表示無法確認。
