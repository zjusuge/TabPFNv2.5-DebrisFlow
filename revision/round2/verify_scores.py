"""Recompute key statistics in Tables S12 to S15. Python 3.9+, standard library only.
Extract the entire archive, then run python verify_scores.py in its directory.
"""
import csv, math, json, statistics, collections
from pathlib import Path
root = Path(__file__).resolve().parent
def read(name):
    with (root / (name + '.csv')).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))
def group(rows, keys):
    out = collections.defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in keys)].append(row)
    return out
def mean_values(part, k):
    return statistics.mean(float(t[k]) for t in part)
def check():
    settings = json.loads((root/'design.json').read_text('utf8'))
    splits = {s['key']:s for s in json.loads((root/'splits.json').read_text('utf8'))}
    for sp in splits.values():
        assert not set(sp['tr']) & set(sp['te'])
        for tr, val in sp['inner']:
            assert not set(tr) & set(val)
            assert sorted(tr + val) == sorted(sp['tr'])
    keys = ['country','design','model','features','mode']
    scores = {}
    for prefix in ('', 'same_input_', 'kr_rf_'):
        src = group(read(prefix+'predictions'), keys)
        for metric in read(prefix+'metrics'):
            key = tuple(metric[k] for k in keys)
            country, design, model, features, mode = key
            pred = src[key]
            assert int(metric['failed']) == 0
            byrep = group(pred, ['repeat'])
            assert len(byrep) == (10 if design == 'random' else 1)
            result = collections.defaultdict(list)
            for pred_rows in byrep.values():
                assert sorted(t['id'] for t in pred_rows) == sorted(settings['ids'][country])
                for t in pred_rows:
                    test = splits[t['split']]['te']
                    assert settings['ids'][country].index(t['id']) in test
                obs = [float(t['observed_m3']) for t in pred_rows]
                err = [float(t['adjusted_m3'])-y for t,y in zip(pred_rows, obs)]
                result['adjusted_rmse'].append(math.sqrt(statistics.mean(x*x for x in err)))
                result['adjusted_mae'].append(statistics.mean(abs(x) for x in err))
                if mode[1] == 'l':
                    z = [math.log10(y/(10000 if country=='CN' else 1)) for y in obs]
                    zbar = statistics.mean(z)
                    resid = [(float(t['log_pred'])-y)**2 for t,y in zip(pred_rows,z)]
                    result['log_r2'].append(1-sum(resid)/sum((y-zbar)**2 for y in z))
            for name, arr in result.items():
                val = statistics.mean(arr)
                assert math.isclose(val, float(metric[name]),rel_tol=1e-8,abs_tol=1e-8), (key,name,val,metric[name])
                scores[key+(name,)] = val
    primary = [v for v in read('original_fold_log_scores') if v['kind']=='primary']
    assert len(primary)==50
    for k, val in [('archived_PFN_A',0.9190),('archived_PFN_B',0.6692)]:
        assert round(mean_values(primary,k),4)==val
    records = read('rank_check')
    def rank(key):
        values = [float(v[key]) for v in records]
        assert len(set(values))==60
        return [sorted(values).index(v)+1 for v in values]
    ranks = zip(rank('V0_1e4m3'),rank('V_landslide_1e4m3'))
    diff = sum((a-b)**2 for a,b in ranks)
    assert diff == 1190
    print('Spearman rho',round(1-6*diff/(60*(60**2-1)),6))
    for suffix in ('','_noL','_noJ','_core','_HL'):
        gains = []
        for design in ('random','regional'):
            def rmse(f):
                return scores['CN',design,'TabPFN',f+suffix,'rl','adjusted_rmse']
            gains.append(round(100*(1-rmse('A')/rmse('B')),1))
        print('Reduction in RMSE (%)',suffix or 'as published',gains)
    print('Verified',len(scores),'distinct metrics and all primary fold means specified above.')
if __name__ == '__main__':
    check()
