"""W13 探索式分析（EDA）

輸入：../W12/credit-clean.csv
      = 原始 credit-dirty.csv 排除 17 筆整列重複、隔離 12 筆 ID 空白後的 190 列
      （課程指定的計算基準；由 W12/clean_credit_data.py 產生）
輸出：終端機印出報告中引用的所有數字；圖存到 figures/
執行：cd W13 && python eda.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 不開視窗，直接存檔
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RANDOM_SEED = 42  # 本腳本沒有隨機步驟，固定只是為了可重現
np.random.seed(RANDOM_SEED)

plt.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "W12" / "credit-clean.csv"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

df = pd.read_csv(SRC)
N = len(df)
assert N == 190, f"基準應為 190 列，實際 {N}"
assert df["ID"].is_unique and df["ID"].notna().all()


def pct(a, b):
    return f"{a}/{b} = {a / b * 100:.2f}%" if b else f"{a}/0 = 無法計算"


def rate_table(key, label):
    g = df.groupby(key, dropna=False)["default"].agg(違約數="sum", 筆數="count")
    g["違約率%"] = (g["違約數"] / g["筆數"] * 100).round(2)
    g.index = g.index.map(lambda v: "NULL" if pd.isna(v) else v)
    print(f"\n--- {label} ---")
    print(g.to_string())
    return g


print("=" * 60)
print(f"資料來源：{SRC.relative_to(HERE.parent)}，共 {N} 列、{df.shape[1]} 欄")

# ---------- 1. 整體分佈 ----------
n_def = int(df["default"].sum())
print("\n[1] 整體違約率：", pct(n_def, N))
print("    非違約：", pct(N - n_def, N))
print("    LEAK_FUTURE_DEFAULT 與 default 完全相同的列數：",
      int((df["LEAK_FUTURE_DEFAULT"] == df["default"]).sum()), f"/ {N}（洩漏欄位，不分析、不建模）")

print("\n[1b] 各欄缺值（NULL）")
for c in ["AGE", "MARITAL_STATUS", "PAY_0", "BILL_AMT1", "signup_at"]:
    k = int(df[c].isna().sum())
    print(f"    {c:15s} {pct(k, N)}")

# ---------- 2. 25–35 歲族群 ----------
age_valid = df[df["AGE"].notna()]
nv = len(age_valid)
tgt = age_valid[age_valid["AGE"].between(25, 35)]
print("\n[2] 年齡")
print("    有效年齡樣本：", pct(nv, N))
print("    AGE 描述統計：", age_valid["AGE"].describe().round(2).to_dict())
print("    25–35 歲樣本數：", len(tgt))
print("    25–35 歲佔有效年齡樣本：", pct(len(tgt), nv))
print("    25–35 歲佔全部 190 列：", pct(len(tgt), N))
print("    25–35 歲違約率：", pct(int(tgt["default"].sum()), len(tgt)))
other = age_valid[~age_valid["AGE"].between(25, 35)]
print("    其他有效年齡違約率：", pct(int(other["default"].sum()), len(other)))
miss_age = df[df["AGE"].isna()]
print("    AGE 缺值者違約率：", pct(int(miss_age["default"].sum()), len(miss_age)))
bins = [18, 25, 36, 46, 56, 101]
labels = ["18-24", "25-35", "36-45", "46-55", "56+"]
df["AGE_BAND"] = pd.cut(df["AGE"], bins=bins, labels=labels, right=False)
rate_table("AGE_BAND", "年齡分組 × 違約（NULL = 無年齡資料）")
print("\n    25–35 歲族群內部：")
print("    PAY_0 分佈：", tgt["PAY_0"].value_counts(dropna=False).sort_index().to_dict())
print("    PAY_0 ≥ 1 者違約：", pct(int(tgt.loc[tgt["PAY_0"] >= 1, "default"].sum()), int((tgt["PAY_0"] >= 1).sum())))
print("    BILL_AMT1 = 0（新戶未出帳）：", pct(int((tgt["BILL_AMT1"] == 0).sum()), len(tgt)))

# ---------- 3. 關鍵變數與違約 ----------
print("\n[3] 關鍵變數與違約")
pay = rate_table("PAY_0", "PAY_0（-2 無應繳、-1 全額繳清、0 繳最低、≥1 逾期月數、NULL = 原 late）")
df["PAY_GROUP"] = np.select(
    [df["PAY_0"].isna(), df["PAY_0"] <= 0, df["PAY_0"] >= 1],
    ["NULL(原 late)", "≤0 未逾期", "≥1 已逾期"], default="?")
rate_table("PAY_GROUP", "PAY_0 分三群")

print("\n--- BILL_AMT1 ---")
b = df["BILL_AMT1"]
print("    描述統計（不含 NULL）：", b.describe().round(1).to_dict())
df["BILL_GROUP"] = np.select(
    [b.isna(), b == 0, b > 0], ["NULL(同步失敗)", "0(新戶未出帳)", ">0 有帳單"], default="?")
rate_table("BILL_GROUP", "BILL_AMT1 分三群")
pos = df[b > 0]
med = pos["BILL_AMT1"].median()
df["BILL_HL"] = np.where(b > med, "高於中位數", np.where(b > 0, "低於等於中位數", None))
print(f"    >0 帳單的中位數：{med:.0f}")
rate_table("BILL_HL", "BILL_AMT1 > 0 依中位數切兩半")

rate_table("MARITAL_STATUS", "MARITAL_STATUS（NULL = 拒答；依法不得用於授信決策，僅作描述）")

# ---------- 4. 圖 ----------
fig, ax = plt.subplots(figsize=(7, 4))
order = [-2, -1, 0, 1, 2]
g = df.groupby("PAY_0")["default"].agg(["sum", "count"]).reindex(order)
na = df[df["PAY_0"].isna()]["default"]
xs = [str(v) for v in order] + ["NULL\n(原 late)"]
rates = list(g["sum"] / g["count"] * 100) + [na.mean() * 100]
counts = list(g["count"]) + [len(na)]
bars = ax.bar(xs, rates, color="#4C72B0")
for bar, r, c in zip(bars, rates, counts):
    ax.text(bar.get_x() + bar.get_width() / 2, r + 1, f"{r:.1f}%\nn={c}", ha="center", fontsize=9)
ax.axhline(n_def / N * 100, ls="--", c="gray", lw=1, label=f"整體 {n_def / N * 100:.1f}%")
ax.set_ylabel("違約率 (%)")
ax.set_xlabel("PAY_0")
ax.set_title(f"PAY_0 各值的違約率（N={N}）")
ax.set_ylim(0, 65)
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "fig1_pay0_default_rate.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 4))
t = df.groupby("AGE_BAND", observed=False)["default"].agg(["sum", "count"])
xs = list(t.index.astype(str)) + ["NULL"]
counts = list(t["count"]) + [len(miss_age)]
defs = list(t["sum"]) + [int(miss_age["default"].sum())]
ax.bar(xs, counts, color="#BBBBBB", label="筆數")
ax.bar(xs, defs, color="#C44E52", label="其中違約")
for i, (c, d) in enumerate(zip(counts, defs)):
    ax.text(i, c + 2, f"{d}/{c}", ha="center", fontsize=9)
ax.set_title(f"年齡分組樣本數與違約數（N={N}，141 筆無年齡）")
ax.set_ylabel("筆數")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "fig2_age_band_counts.png", dpi=150)

print("\n圖已存：figures/fig1_pay0_default_rate.png、figures/fig2_age_band_counts.png")
