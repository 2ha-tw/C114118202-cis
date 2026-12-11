"""W14 特徵決策的資料檢查

輸入：../W12/credit-clean.csv（190 列；W12 clean_credit_data.py 的輸出）
輸出：終端機印出 feature_decision_log.md、change_impact_analysis.md 引用的所有本機數字
執行：cd W14 && python feature_check.py
需要：pandas、numpy、scipy、scikit-learn；random seed 固定為 42（RANDOM_SEED），不連網

注意：本週資料沒有 collection_flag 欄位，所以這支程式「不能」驗證它。
      collection_flag 的判斷來自 Leo／Ethan 的對話與網站的模型訓練模擬，
      這裡只能用同樣是事後欄位的 LEAK_FUTURE_DEFAULT 示範洩漏長什麼樣子。
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mutual_info_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42  # 固定 seed：交叉驗證的切分、排列檢定都用它，同一份資料重跑結果相同
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "W12" / "credit-clean.csv"

df = pd.read_csv(SRC)
N = len(df)
assert N == 190, f"基準應為 190 列，實際 {N}"
y = df["default"].astype(int).to_numpy()
print(f"列數 {N}，違約 {y.sum()}（{y.mean() * 100:.2f}%）")
print("欄位：", list(df.columns))
print("collection_flag 在資料裡嗎？", "collection_flag" in df.columns)


def section(title):
    print("\n" + "=" * 8, title, "=" * 8)


# ---------------------------------------------------------------- 1. 特徵矩陣
# PAY_0：類別代碼；NULL = 原始 late（確定逾期但不知月數），保留成獨立類別，不用眾數填
pay = df["PAY_0"]
X_pay = pd.DataFrame(
    {
        "pay_overdue": (pay >= 1).astype(int),  # 已逾期（1、2）
        "pay_late_unknown": pay.isna().astype(int),  # late
        "pay_level": pay.fillna(0).clip(lower=-2, upper=2),  # 有順序的代碼；late 另有指標
    }
)
# BILL_AMT1：0 = 新戶未出帳；NULL = 同步失敗，用缺值指標，金額補 0
bill = df["BILL_AMT1"]
X_bill = pd.DataFrame(
    {
        "bill_log": np.log1p(bill.fillna(0)),
        "bill_new_account": (bill == 0).astype(int),
        "bill_sync_failed": bill.isna().astype(int),
    }
)
# signup_at：有效值只有一個日期，能做的只有「日期是否損毀」
X_signup = pd.DataFrame({"signup_corrupted": df["signup_at"].isna().astype(int)})
X_leak = pd.DataFrame({"LEAK_FUTURE_DEFAULT": df["LEAK_FUTURE_DEFAULT"].astype(int)})
X_id = pd.DataFrame({"ID": df["ID"].astype(float)})

# ---------------------------------------------------------------- 2. 洩漏示範
section("洩漏示範：LEAK_FUTURE_DEFAULT（本週資料中唯一可實測的事後欄位）")
same = int((df["LEAK_FUTURE_DEFAULT"] == df["default"]).sum())
print(f"LEAK_FUTURE_DEFAULT 與 default 相同的列數：{same}/{N}")
print(pd.crosstab(df["LEAK_FUTURE_DEFAULT"], df["default"]))

# ---------------------------------------------------------------- 3. 單變數訊號
section("單變數訊號（各欄位單獨對 default 的 AUC，0.5 = 亂猜）")
print(f"PAY_0 三群分數（未逾期 0／已逾期 1／late 2）AUC："
      f"{roc_auc_score(y, np.where(pay.isna(), 2, (pay >= 1).astype(int))):.3f}")
print(f"BILL_AMT1（空值補 0）AUC：{roc_auc_score(y, bill.fillna(0)):.3f}")
print(f"signup_at 是否損毀 AUC：{roc_auc_score(y, X_signup['signup_corrupted']):.3f}")
print(f"ID AUC：{roc_auc_score(y, df['ID']):.3f}")
print(f"LEAK_FUTURE_DEFAULT AUC：{roc_auc_score(y, df['LEAK_FUTURE_DEFAULT']):.3f}")

section("signup_at 的變異")
valid = df["signup_at"].dropna()
taipei = pd.to_datetime(valid, utc=True).dt.tz_convert("Asia/Taipei").dt.date
print(f"有效 {len(valid)} 列、損毀 {df['signup_at'].isna().sum()} 列；"
      f"有效值換成台北日期後的相異日期數：{taipei.nunique()}（{sorted(set(map(str, taipei)))}）")
t = pd.crosstab(df["signup_at"].isna(), df["default"])
print(t)
a, b = t.loc[True, 1], t.loc[True].sum()
c, d = t.loc[False, 1], t.loc[False].sum()
print(f"日期損毀者違約 {a}/{b} = {a / b * 100:.2f}%；有效者 {c}/{d} = {c / d * 100:.2f}%；"
      f"Fisher p = {stats.fisher_exact(t.to_numpy())[1]:.3f}")


# ---------------------------------------------------------------- 4. 交叉驗證
def cv_auc(X, label):
    """5 折分層 × 重複 20 次；回傳訓練 AUC、驗證 AUC 的平均與標準差"""
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=RANDOM_SEED)
    tr, va = [], []
    Xv = X.to_numpy(dtype=float)
    for tr_idx, va_idx in rskf.split(Xv, y):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        m.fit(Xv[tr_idx], y[tr_idx])
        tr.append(roc_auc_score(y[tr_idx], m.predict_proba(Xv[tr_idx])[:, 1]))
        va.append(roc_auc_score(y[va_idx], m.predict_proba(Xv[va_idx])[:, 1]))
    print(f"{label:<44} 訓練 AUC {np.mean(tr):.3f}｜驗證 AUC {np.mean(va):.3f} ± {np.std(va):.3f}"
          f"｜差距 {np.mean(tr) - np.mean(va):.3f}")
    return np.mean(va)


section("本機基準模型（邏輯斯迴歸，5 折分層交叉驗證重複 20 次，seed 42）")
print("（這是我自己在 190 列上跑的，和網站訓練模擬的數字不是同一個模型，只用來比方向）")
cv_auc(X_pay, "PAY_0")
cv_auc(pd.concat([X_pay, X_bill], axis=1), "PAY_0 + BILL_AMT1  ← 最終採用")
cv_auc(pd.concat([X_pay, X_bill, X_signup], axis=1), "PAY_0 + BILL_AMT1 + signup_at(是否損毀)")
cv_auc(pd.concat([X_pay, X_bill, X_id], axis=1), "PAY_0 + BILL_AMT1 + ID")
cv_auc(pd.concat([X_pay, X_bill, X_leak], axis=1), "PAY_0 + BILL_AMT1 + LEAK_FUTURE_DEFAULT")

# ---------------------------------------------------------------- 5. 代理變數
section("代理變數檢查：留下的特徵會不會間接編碼 AGE／MARITAL_STATUS")
pay3 = pd.Series(np.where(pay.isna(), "late", np.where(pay >= 1, "已逾期", "未逾期")), index=df.index)
bill3 = pd.Series(np.where(bill.isna(), "同步失敗", np.where(bill == 0, "新戶", "有帳單")), index=df.index)

age_ok = df["AGE"].notna()
age_band = pd.cut(df.loc[age_ok, "AGE"], [17, 35, 55, 120], labels=["18–35", "36–55", "56+"])
mar_ok = df["MARITAL_STATUS"].notna()


def assoc(a, b, name):
    t = pd.crosstab(a, b)
    chi2, p, dof, _ = stats.chi2_contingency(t)
    n = t.to_numpy().sum()
    v = np.sqrt(chi2 / (n * (min(t.shape) - 1)))
    mi = mutual_info_score(a, b)
    # 排列檢定：打亂後互資訊有多常 ≥ 實際值
    rng = np.random.default_rng(RANDOM_SEED)
    bv = np.asarray(b)
    perm = [mutual_info_score(a, rng.permutation(bv)) for _ in range(2000)]
    p_perm = (np.sum(np.array(perm) >= mi) + 1) / (len(perm) + 1)
    print(f"{name:<34} n={n:<4} 卡方 p={p:.3f}｜Cramér's V={v:.3f}｜互資訊={mi:.4f} nats"
          f"（排列檢定 p={p_perm:.3f}）")


assoc(pay3[age_ok], age_band, "PAY_0 三群 × AGE 三段")
assoc(bill3[age_ok], age_band, "BILL_AMT1 三群 × AGE 三段")
assoc(pay3[mar_ok], df.loc[mar_ok, "MARITAL_STATUS"], "PAY_0 三群 × MARITAL_STATUS")
assoc(bill3[mar_ok], df.loc[mar_ok, "MARITAL_STATUS"], "BILL_AMT1 三群 × MARITAL_STATUS")

r, p = stats.spearmanr(df.loc[age_ok & pay.notna(), "PAY_0"], df.loc[age_ok & pay.notna(), "AGE"])
print(f"PAY_0 代碼 × AGE Spearman ρ = {r:.3f}（p = {p:.3f}，n = {(age_ok & pay.notna()).sum()}）")
r, p = stats.spearmanr(df.loc[age_ok & bill.notna(), "BILL_AMT1"], df.loc[age_ok & bill.notna(), "AGE"])
print(f"BILL_AMT1 × AGE Spearman ρ = {r:.3f}（p = {p:.3f}，n = {(age_ok & bill.notna()).sum()}）")

# 缺值本身會不會是代理：AGE 有沒有填 × 留下的特徵
assoc(pay3, np.where(age_ok, "有年齡", "缺年齡"), "PAY_0 三群 × AGE 是否缺值")
assoc(bill3, np.where(age_ok, "有年齡", "缺年齡"), "BILL_AMT1 三群 × AGE 是否缺值")

# ---------------------------------------------------------------- 6. 兩個特徵能分到多細
section("留下的兩個特徵能把申請人分到多細（PAY_0 三群 × BILL_AMT1 三群 = 9 格）")
cell = pd.DataFrame({"PAY_0": pay3, "BILL_AMT1": bill3, "default": y})
g = cell.groupby(["PAY_0", "BILL_AMT1"])["default"].agg(違約數="sum", 件數="count")
g["違約率%"] = (g["違約數"] / g["件數"] * 100).round(2)
g["佔全部%"] = (g["件數"] / N * 100).round(2)
print(g)
print("最小的一格也有", int(g["件數"].min()), "件（", f"{g['件數'].min() / N * 100:.2f}%", "）；"
      "同一格裡的人特徵完全相同（金額除外），模型沒有依據再往下排序")

# ---------------------------------------------------------------- 7. ID 為什麼不能用
section("ID：識別碼，卻和 default 有假相關")
r, p = stats.spearmanr(df["ID"], y)
print(f"ID × default Spearman ρ = {r:.3f}（p = {p:.3f}）")
q = pd.qcut(df["ID"], 4)
print(pd.crosstab(q, df["default"]))
print("這批資料裡編號越後面違約略少（未達 0.05 顯著），編號本身沒有業務意義；"
      "新申請人的 ID 一定比訓練資料都大，模型若學到這個方向，會把新申請人都外推成低風險，"
      "所以識別碼不能當特徵")

# ---------------------------------------------------------------- 8. 事後公平性
section("事後公平性檢查（Claire 確認：AGE 不進模型，但可事後拿來檢查）")
print("最終特徵下風險最高的一群是 PAY_0 = late（31 件）。假設擋掉這一群，看被擋的人落在哪個年齡段")
blocked = pay.isna().to_numpy()
k = int(blocked.sum())
print(f"擋 {k} 件（{k / N * 100:.2f}%）：其中違約 {y[blocked].sum()} 件；"
      f"核准件違約率 {y[~blocked].sum()}/{(~blocked).sum()} = {y[~blocked].mean() * 100:.2f}%"
      f"（原本 {y.mean() * 100:.2f}%）")
young = ((df["AGE"] >= 25) & (df["AGE"] <= 35)).to_numpy()
other = age_ok.to_numpy() & ~young
miss = ~age_ok.to_numpy()
print(f"25–35 歲被擋 {blocked[young].sum()}/{young.sum()}；其他有效年齡被擋 {blocked[other].sum()}/{other.sum()}；"
      f"缺年齡被擋 {blocked[miss].sum()}/{miss.sum()}")
tt = np.array([[blocked[young].sum(), (~blocked[young]).sum()], [blocked[other].sum(), (~blocked[other]).sum()]])
print(f"25–35 歲 對 其他有效年齡 的被擋比例 Fisher p = {stats.fisher_exact(tt)[1]:.3f}"
      "（25–35 歲只有 14 人，沒有檢定力，只能當作流程示範）")
