"""Recalculate the extra results in Tables S13 to S15. Standard library only."""
import csv
import json
import math
from pathlib import Path
from statistics import mean
from collections import defaultdict, Counter

root = Path(__file__).resolve().parent

def read(name):
    with (root / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def require(expr, detail):
    if not expr:
        raise ValueError(detail)

def ratio(a, b):
    return f"{100 * (1 - a / b):.1f}%"

def units(value):
    return f"{value:,.0f}"

obs = defaultdict(list)
for src in ["predictions", "kr_rf_predictions"]:
    for row in read(src):
        if src == "kr_rf_predictions" and row["model"] != "RF":
            continue
        key = row["features"], row["model"], row["mode"], row["design"]
        obs[key].append(row)

def get_rows(feature, model, mode, design):
    result = obs[feature, model, mode, design]
    n = 63 if feature.startswith("KR") else 60
    repeats = 10 if design == "random" else 1
    require(len(result) == n * repeats, (feature, model, mode, design))
    require(len({(r["repeat"], r["id"]) for r in result}) == len(result), "Duplicate test cases")
    return result

def metric(rows, measure="rmse"):
    by_rep = defaultdict(list)
    for r in rows:
        by_rep[r["repeat"]].append(float(r["adjusted_m3"]) - float(r["observed_m3"]))
    def score(e):
        if measure == "mae":
            return mean(abs(v) for v in e)
        return math.sqrt(mean(v*v for v in e))
    return mean(score(vals) for vals in by_rep.values())

def paired(a,b):
    def ids(rows):
        return {(r["id"], r["region"], r["split"], r["observed_m3"]) for r in rows}
    require(ids(a) == ids(b), "Unmatched test cases")

def gains(suffix, mode):
    result = []
    for design in ["random", "regional"]:
        a, b = [get_rows(group+suffix, "TabPFN", mode, design) for group in "AB"]
        paired(a,b)
        for measure in ["rmse", "mae"]:
            result.append(ratio(metric(a,measure), metric(b,measure)))
    return result

tables = json.loads((root / "tables_s13_s15_expected.json").read_text(encoding="utf-8"))
for mode, row in zip(["rr", "lr", "rl", "ll"], tables["scale"]):
    require(gains("", mode) == row[2:], ("S13",mode))
# Upper panel of S13. The rows are paired by split and catchment.
ref_regional = get_rows("A", "TabPFN", "rr", "regional")
ref_random = get_rows("A", "TabPFN", "rr", "random")
for row in tables["scale_errors"]:
    feature, x, y, *expected = row
    mode = x[0].lower() + y[0].lower()
    scores = []
    for design, ref in [("random", ref_random), ("regional", ref_regional)]:
        test = get_rows(feature, "TabPFN", mode, design)
        paired(test, ref)
        for measure in ("rmse", "mae"):
            scores.append(units(metric(test, measure)))
        if design == "regional":
            require(len({v["region"] for v in test}) == 6, "Region count")
            count = sum(0.5 <= float(v["adjusted_m3"]) / float(v["observed_m3"]) <= 2 for v in test)
            scores.append(str(count))
    require(scores == expected, ("S13 errors and count", feature, mode, scores))
print("Verified all 32 volume errors and 8 regional counts in Table S13.")
for suffix, row in zip(["", "_noL", "_noJ", "_core", "_HL"], tables["geo"]):
    require(gains(suffix, "rl") == row[1:], ("S14",suffix))
for idx, design in enumerate(["random", "regional"]):
    raw, logged, both = [get_rows("A","TabPFN",mode,design) for mode in ("rr","rl","ll")]
    paired(raw, logged)
    paired(raw, both)
    require(ratio(metric(logged),metric(raw)) == ["23.3%","24.8%"][idx], "S13 RMSE")
    require(ratio(metric(logged,"mae"),metric(raw,"mae")) == ["15.5%","17.5%"][idx], "S13 MAE")
    require(ratio(metric(both),metric(raw)) == ["31.3%","30.9%"][idx], "S13 both")
    require(units(metric(get_rows("A","EN","rr",design))) == ["896,445","975,140"][idx], "EN")
    a,b = [get_rows(f,"TabPFN","rl",design) for f in ("KR4","KR3")]
    paired(a,b)
    require(ratio(metric(a),metric(b)) == ["5.9%","1.4%"][idx], "S15 rain")

cols = [get_rows(feat,model,mode,"regional") for feat,model,mode in [
    ("KR4","OLS","ll"), ("KR4","RF","rl"), ("KR4","TabPFN","rl"),
    ("KR3","TabPFN","rl"), ("KR3","RF","rl")]]
for rows in cols:
    paired(rows,cols[0])
for district,n,*expected in tables["kr"]:
    subsets = [[r for r in rows if r["region"] == district] for rows in cols]
    require(all(len(v) == int(n) for v in subsets), "District count")
    values = [metric(s) for s in subsets]
    require([units(x) for x in values] == expected, ("S15",district))
    require(values[2] < min(values[:2]), ("District comparison",district))
require([ratio(metric(cols[2]),metric(c)) for c in cols[:2]] == ["39.9%","34.5%"], "S15")
rain = {r["ID"]:float(r["CR_mm"]) for r in read("korea_input")}
require(Counter(rain.values()) == {364.5:22,431.5:18,319.0:12,358.5:11}, "Rainfall totals")
for design,expected in [("random",(630,630,0)),("regional",(63,0,52))]:
    partitions = defaultdict(set)
    for r in get_rows("KR4","TabPFN","rl",design):
        partitions[r["split"]].add(r["id"])
    total = matched = outside = 0
    for ids in partitions.values():
        tr = {rain[i] for i in rain if i not in ids}
        for sid in ids:
            total += 1
            matched += rain[sid] in tr
            outside += rain[sid] < min(tr) or rain[sid] > max(tr)
    require((total,matched,outside) == expected, "Held-out rainfall support")

# Invert the correlation matrix of the predictors by pivoted elimination.
def inverse(a):
    n=len(a)
    aug = [r[:] + [float(i == j) for j in range(n)] for i,r in enumerate(a)]
    for k in range(n):
        pos=max(range(k,n),key=lambda i:abs(aug[i][k]))
        aug[k],aug[pos]=aug[pos],aug[k]
        aug[k]=[x / aug[k][k] for x in aug[k]]
        for j in range(n):
            if j != k:
                aug[j]=[x-aug[j][k]*y for x,y in zip(aug[j],aug[k])]
    return [r[n:] for r in aug]
cn=read("rank_check")
vif=json.loads((root / "vif.json").read_text(encoding="utf-8"))
for name, tab in vif.items():
    z=[]
    for key in tab["variables"]:
        x=[float(r[key]) for r in cn]
        if "log" in name:
            x=[math.log10(v) for v in x]
        mu=mean(x)
        norm=math.sqrt(sum((v-mu)**2 for v in x))
        z.append([(v-mu)/norm for v in x])
    inv=inverse([[sum(a*b for a,b in zip(x,y)) for x in z] for y in z])
    for k,v in enumerate(tab["variables"].values()):
        require(math.isclose(v["VIF"],inv[k][k],rel_tol=1e-8), ("VIF",name,k))
        require(math.isclose(v["tolerance"],1/inv[k][k],rel_tol=1e-8), ("Tolerance",name,k))
print("Verified the additional scale, geometry, collinearity, district and rainfall results in Tables S13 to S15.")
