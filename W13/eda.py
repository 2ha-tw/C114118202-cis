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

# ======================================================================
# 5. 不確定性：Wilson 95% 信賴區間 + 檢定
#    小樣本比例不能只看點估計；檢定只當「探索性」參考（同一份資料找出的分組）
# ======================================================================
from scipy import stats  # noqa: E402


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h) * 100, (c + h) * 100


def ci_line(name, mask):
    k, n = int(df.loc[mask, "default"].sum()), int(mask.sum())
    lo, hi = wilson(k, n)
    print(f"    {name:22s} {k:>3}/{n:<3} = {k / n * 100:6.2f}%   95% CI [{lo:5.1f}%, {hi:5.1f}%]")


print("\n[5] 違約率 95% 信賴區間（Wilson）")
ci_line("整體", df["default"].notna())
ci_line("PAY_0 ≤ 0 未逾期", df["PAY_0"] <= 0)
ci_line("PAY_0 ≥ 1 已逾期", df["PAY_0"] >= 1)
ci_line("PAY_0 NULL（late）", df["PAY_0"].isna())
ci_line("已逾期 + late", (df["PAY_0"] >= 1) | df["PAY_0"].isna())
ci_line("BILL_AMT1 = 0 新戶", b == 0)
ci_line("BILL_AMT1 > 0 有帳單", b > 0)
ci_line("BILL_AMT1 NULL", b.isna())
ci_line("AGE 25–35", df["AGE"].between(25, 35))
ci_line("AGE 有效但非 25–35", df["AGE"].notna() & ~df["AGE"].between(25, 35))
ci_line("AGE NULL", df["AGE"].isna())


def chi2(label, groups):
    tab = pd.crosstab(groups, df["default"])
    chi, p, dof, exp = stats.chi2_contingency(tab)
    small = (exp < 5).sum()
    print(f"    {label}: χ²={chi:.2f}, df={dof}, p={p:.2g}（期望次數 <5 的格數：{small}）")
    return p


print("\n[5b] 卡方獨立性檢定（探索性；同一份資料找出的分組，不能當驗證）")
chi2("PAY_0 三群（未逾期／已逾期／late）× default", df["PAY_GROUP"])
chi2("BILL_AMT1 三群（0／>0／NULL）× default", df["BILL_GROUP"])
chi2("MARITAL_STATUS（含 NULL）× default", df["MARITAL_STATUS"].fillna("NULL"))
def two_by_two(mask_a, mask_b):
    """[[A 組違約, A 組未違約], [B 組違約, B 組未違約]]"""
    ka, na_ = int(df.loc[mask_a, "default"].sum()), int(mask_a.sum())
    kb, nb = int(df.loc[mask_b, "default"].sum()), int(mask_b.sum())
    return [[ka, na_ - ka], [kb, nb - kb]]


t1 = two_by_two(df["PAY_0"] >= 1, df["PAY_0"] <= 0)
print("    已逾期 vs 未逾期 Fisher 精確檢定：表 %s，勝算比 = %.2f, p = %.5f" % ((t1,) + tuple(stats.fisher_exact(t1))))
t3 = two_by_two(df["PAY_0"].isna(), df["PAY_0"] >= 1)
print("    late vs 已逾期 Fisher 精確檢定：表 %s，勝算比 = %.2f, p = %.4f" % ((t3,) + tuple(stats.fisher_exact(t3))))
t2 = two_by_two(b == 0, b > 0)
print("    新戶 vs 有帳單 Fisher 精確檢定：表 %s，勝算比 = %.2f, p = %.4f" % ((t2,) + tuple(stats.fisher_exact(t2))))
t4 = two_by_two(df["AGE"].between(25, 35), df["AGE"].notna() & ~df["AGE"].between(25, 35))
print("    25–35 vs 其他有效年齡 Fisher 精確檢定：表 %s，勝算比 = %.2f, p = %.4f" % ((t4,) + tuple(stats.fisher_exact(t4))))
rho, p_rho = stats.spearmanr(df.dropna(subset=["PAY_0"])["PAY_0"], df.dropna(subset=["PAY_0"])["default"])
print(f"    PAY_0（有值者）與 default 的 Spearman 等級相關：ρ = {rho:.3f}, p = {p_rho:.5f}")

# ======================================================================
# 6. 缺值機制：缺不缺，跟違約有沒有關？（缺值不隨機 → 刪除或補值都會造成偏誤）
# ======================================================================
print("\n[6] 缺值與違約（缺值組 vs 有值組）")
for c in ["AGE", "MARITAL_STATUS", "PAY_0", "BILL_AMT1", "signup_at"]:
    m = df[c].isna()
    k1, n1 = int(df.loc[m, "default"].sum()), int(m.sum())
    k0, n0 = int(df.loc[~m, "default"].sum()), int((~m).sum())
    _, p = stats.fisher_exact([[k1, n1 - k1], [k0, n0 - k0]])
    print(f"    {c:15s} 缺值 {k1}/{n1} = {k1 / n1 * 100:5.2f}%  有值 {k0}/{n0} = {k0 / n0 * 100:5.2f}%  Fisher p = {p:.3f}")
print("    AGE 缺值 × PAY_0 缺值 交叉表：")
print(pd.crosstab(df["AGE"].isna().map({True: "AGE 缺", False: "AGE 有"}),
                  df["PAY_0"].isna().map({True: "PAY_0 缺(late)", False: "PAY_0 有"})).to_string())
print("    如果只用「AGE 有值」的 49 列分析，PAY_0 分群的組成會變成：",
      df.loc[df["AGE"].notna(), "PAY_GROUP"].value_counts().to_dict(),
      "；全體是：", df["PAY_GROUP"].value_counts().to_dict())

# ======================================================================
# 7. 期間與代表性
# ======================================================================
print("\n[7] 期間與代表性")
sa = pd.to_datetime(df["signup_at"], utc=True)
print(f"    signup_at 有值 {int(sa.notna().sum())} 列，最早 {sa.min()}，最晚 {sa.max()}")
print("    換成台北時間的日期分佈：", sa.dt.tz_convert("Asia/Taipei").dt.date.value_counts(dropna=False).to_dict())
print("    → 有值的申請全部落在台北時間 2024-01-02 同一天，資料只代表單一批次，不能看季節或趨勢。")
print(f"    有效年齡 49 列中：18–24 歲 {int(df['AGE'].between(18, 24).sum())}、25–35 歲 {int(df['AGE'].between(25, 35).sum())}、"
      f"36 歲以上 {int((df['AGE'] >= 36).sum())}")

# ======================================================================
# 8. 業務試算：如果用 PAY_0 擋件，核准件違約率與「被擋比例」會怎樣？
#    假設這 190 件原本全部核准（目前實際核准率未知，章程未知 1）
# ======================================================================
print("\n[8] 擋件規則試算（基準：190 件全部核准，違約率 24.74%）")
rules = {
    "擋 late": df["PAY_0"].isna(),
    "擋 PAY_0 ≥ 2": df["PAY_0"] >= 2,
    "擋 late + PAY_0 ≥ 2": df["PAY_0"].isna() | (df["PAY_0"] >= 2),
    "擋 late + PAY_0 ≥ 1": df["PAY_0"].isna() | (df["PAY_0"] >= 1),
}
for name, rej in rules.items():
    keep = ~rej
    k, n = int(df.loc[keep, "default"].sum()), int(keep.sum())
    caught = int(df.loc[rej, "default"].sum())
    print(f"    {name:20s} 擋掉 {int(rej.sum()):>3} 件（{rej.mean() * 100:5.2f}%）"
          f"，其中真違約 {caught}、誤擋 {int(rej.sum()) - caught}；核准件違約率 {k}/{n} = {k / n * 100:5.2f}%")
print("    → 單靠 PAY_0，就算只擋 late 也要擋掉 16.32% 的申請，超過「核准率最多降 5 個百分點」；")
print("      要在 5 個百分點內，必須是更細的風險分數排序（W14 特徵工程／建模），不能只用一條規則。")

# 圖 3：缺值組 vs 有值組違約率
fig, ax = plt.subplots(figsize=(7, 4))
cols = ["AGE", "MARITAL_STATUS", "PAY_0", "BILL_AMT1", "signup_at"]
miss_r = [df.loc[df[c].isna(), "default"].mean() * 100 for c in cols]
have_r = [df.loc[df[c].notna(), "default"].mean() * 100 for c in cols]
x = np.arange(len(cols))
ax.bar(x - 0.2, have_r, 0.4, label="有值", color="#4C72B0")
ax.bar(x + 0.2, miss_r, 0.4, label="缺值", color="#DD8452")
for i, c in enumerate(cols):
    ax.text(i + 0.2, miss_r[i] + 1, f"n={int(df[c].isna().sum())}", ha="center", fontsize=8)
ax.axhline(n_def / N * 100, ls="--", c="gray", lw=1)
ax.set_xticks(x)
ax.set_xticklabels(cols, fontsize=9)
ax.set_ylabel("違約率 (%)")
ax.set_title(f"各欄缺值組與有值組的違約率（N={N}）")
ax.set_ylim(0, 58)
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "fig3_missing_vs_default.png", dpi=150)
print("\n圖已存：figures/fig3_missing_vs_default.png")
