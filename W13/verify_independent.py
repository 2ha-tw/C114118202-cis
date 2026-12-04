"""獨立複算：只用 csv 標準庫，從原始 credit-dirty.csv 自己做「排除整列重複 + ID 空白」，不依賴 W12 腳本與 pandas。"""
import csv
import sys
from collections import defaultdict

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
seen, base = set(), []
for r in rows:
    key = tuple(r.values())
    if key in seen:
        continue
    seen.add(key)
    if r["ID"].strip() == "":
        continue
    base.append(r)
print("raw", len(rows), "base", len(base), "unique ids", len({r["ID"].strip() for r in base}))


def age(r):
    try:
        a = int(r["AGE"])
        return a if 18 <= a <= 100 else None
    except ValueError:
        return None


def pay(r):
    try:
        return int(r["PAY_0"])
    except ValueError:
        return None


def bill(r):
    v = r["BILL_AMT1"].strip()
    if v == "":
        return 0
    try:
        return int(float(v))
    except ValueError:
        return None


d = lambda r: int(r["default"])
N = len(base)
print("default", sum(map(d, base)), N)
valid = [r for r in base if age(r) is not None]
t = [r for r in valid if 25 <= age(r) <= 35]
print("valid age", len(valid), "25-35", len(t), "def", sum(map(d, t)))
g = defaultdict(lambda: [0, 0])
for r in base:
    p = pay(r)
    k = "late" if p is None else ("<=0" if p <= 0 else ">=1")
    g[k][0] += d(r); g[k][1] += 1
    g["pay=" + str(p)][0] += d(r); g["pay=" + str(p)][1] += 1
    bb = bill(r)
    k = "billNULL" if bb is None else ("bill0" if bb == 0 else "bill>0")
    g[k][0] += d(r); g[k][1] += 1
    a = age(r)
    k = "ageNULL" if a is None else ("18-24" if a < 25 else "25-35" if a <= 35 else "36-45" if a <= 45 else "46-55" if a <= 55 else "56+")
    g[k][0] += d(r); g[k][1] += 1
    ms = r["MARITAL_STATUS"].strip().lower()
    g["ms=" + (ms if ms in ("single", "married", "divorced") else "NULL")][0] += d(r)
    g["ms=" + (ms if ms in ("single", "married", "divorced") else "NULL")][1] += 1
    g["leak==default"][0] += int(r["LEAK_FUTURE_DEFAULT"] == r["default"]); g["leak==default"][1] += 1
for k in sorted(g):
    print(f"{k:15s} {g[k][0]}/{g[k][1]}")
