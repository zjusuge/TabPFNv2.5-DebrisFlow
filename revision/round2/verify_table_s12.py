"""Recalculate Table S12, panels A to E, from archived predictions. Python 3.8+."""
import csv
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent

def load(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))

def check(condition, detail):
    if not condition:
        raise ValueError(detail)

models = ["A/TabPFN/rl", "A/OLS/rl", "V/TabPFN/rl", "V/OLS/rl", "V/OLS/rr"]
regions = ["Gaochuan", "Qingping", "Yingxiu", "Road 213", "Longchi", "Beichuan"]
main = load("predictions.csv")
extra = load("same_input_predictions.csv")
rows = {}
for model in models:
    source = extra if model == models[2] else main
    for design in ["random", "regional"]:
        rows[model, design] = [r for r in source if r["country"] == "CN"
                               and r["design"] == design
                               and "/".join(r[k] for k in ("features", "model", "mode")) == model]

def score(records):
    squared, residuals, hits = [], [], 0
    for r in records:
        observed = float(r["observed_m3"])
        adjusted = float(r["adjusted_m3"])
        squared.append((adjusted - observed) ** 2)
        hits += int(0.5 * observed <= adjusted <= 2 * observed)
        if r["mode"].endswith("l"):
            residuals.append(abs(math.log10(observed / 10000) - float(r["log_pred"])))
    result = {"N": len(records), "count": hits, "RMSE_m3": math.sqrt(mean(squared))}
    if residuals:
        z = [math.log10(float(r['observed_m3'])/10000) for r in records]
        center = mean(z)
        result["R2_log"] = 1 - sum(x*x for x in residuals)/sum((x-center)**2 for x in z)
        result["RMSE_log"] = math.sqrt(mean(x*x for x in residuals))
        result["MAE_log"] = mean(residuals)
    return result

stats = {}
for design in ["random", "regional"]:
    keys = None
    for model in models:
        group = rows[model, design]
        observed = {(r["split"], r["region"], r["id"], float(r["observed_m3"])) for r in group}
        check(len(group) == len(observed) == (600 if design == "random" else 60), (model, design))
        if keys is not None:
            check(keys == observed, "Unmatched test predictions")
        keys = observed
        if design == "random":
            repeats = sorted({r["repeat"] for r in group})
            check(len(repeats) == 10, "Expected ten repetitions")
            scores = []
            for rep in repeats:
                held_out = [r for r in group if r["repeat"] == rep]
                check(len(held_out) == len({r["id"] for r in held_out}) == 60, rep)
                check(len({r["fold"] for r in held_out}) == 5, "Expected five folds")
                scores.append(score(held_out))
            stats[model, design] = {k: mean(s[k] for s in scores) for k in scores[0]}
        else:
            check(len({r["id"] for r in group}) == 60, "Expected 60 unique catchments")
            check({r["region"] for r in group} == set(regions), "Region names")
            stats[model, design] = score(group)
            for region in regions:
                stats[model, region] = score([r for r in group if r["region"] == region])

def improvement(a, b, name="RMSE_log"):
    return f"{100 * (1 - a[name] / b[name]):.1f}%"

def log_num(x):
    return f"{x:.4f}"

result = []
for m in models[:-1]:
    result.append(["A", m] + [log_num(stats[m,d]["R2_log"]) for d in ("random","regional")])
source = load("rank_check.csv")
check(len(source)==60, "Full sample")
def fit_r2(x,y):
    xx, yy = mean(x), mean(y)
    cross = sum((u-xx)*(v-yy) for u,v in zip(x,y))
    return cross**2 / (sum((u-xx)**2 for u in x)*sum((v-yy)**2 for v in y))
deposit = [float(r["V_landslide_1e4m3"]) for r in source]
event = [float(r["V0_1e4m3"]) for r in source]
log_event = list(map(math.log10,event))
log_deposit = list(map(math.log10,deposit))
for name,x,y in [("Fig. 2d dashed",deposit,log_event), ("Fig. 2d solid",log_deposit,log_event), ("Original units",deposit,event)]:
    result.append(["B", name, log_num(fit_r2(x,y))])
slope = sum((x-mean(log_deposit))*(y-mean(log_event)) for x,y in zip(log_deposit,log_event))/sum((x-mean(log_deposit))**2 for x in log_deposit)
check(round(slope,3)==1.004, "Fig. 2d slope")
def by_id(tag):
    return {int(r["id"]):abs(float(r["log_pred"])-math.log10(float(r["observed_m3"])/10000)) for r in rows[tag,"regional"]}
pfn, ols = [by_id(m) for m in models[:2]]
check(sum(pfn[i]<ols[i] for i in pfn)==51, "Regional paired errors")
for m in models[:-1]:
    result.append(["C", m] + [log_num(stats[m, d][k]) for d in ["random", "regional"]
                               for k in ["RMSE_log", "MAE_log"]])
for area in regions + ["regional"]:
    a, b = (stats[m, area] for m in models[:2])
    result.append(["D", "Pooled" if area == "regional" else area, str(a["N"]),
                   log_num(a["RMSE_log"]), log_num(b["RMSE_log"]), improvement(a, b),
                   improvement(a, b, "MAE_log"), str(a["count"]), str(b["count"])])
for m in models:
    result.append(["E", m] + [f"{stats[m, d]['RMSE_m3']:,.0f}" for d in ["random", "regional"]]
                  + [str(stats[m, "regional"]["count"])])
for m1, m2 in [(models[0], models[1]), (models[2], models[3])]:
    for design in ("random", "regional"):
        a, b = stats[m1, design], stats[m2, design]
        result.append(["C note", m1, design, improvement(a, b), improvement(a, b, "MAE_log")])
errors = {r["id"]: (float(r["adjusted_m3"]) - float(r["observed_m3"]))**2
          for r in rows[models[1], "regional"]}
result.append(["E note", "Catchment 36 share of regional squared error for A/OLS/rl",
               f"{100 * errors['36'] / sum(errors.values()):.1f}%"])
result.append(["E note", "Nonpositive random predictions for V/OLS/rr",
               str(sum(float(r["adjusted_m3"]) <= 0 for r in rows[models[-1], "random"]))])
with (HERE / "table_s12_expected.tsv").open(encoding="utf-8", newline="") as handle:
    expected = list(csv.reader(handle, delimiter="\t"))
check(len(result) == len(expected), "Row count")
for actual, target in zip(result, expected):
    check(actual == target, (actual, target))
    print("\t".join(actual))
print("Verified Table S12 panels A to E, including reductions and counts.")
