"""Values of the saved exact networks (work/longclause/exact, constant learning rate, 5,000 steps) and of the saved networks trained with the labels alone (four premises, equal
time), computed with the same function as the new runs. Writes exact_stored.json (read by summary.py) and labels_stored.json."""
import json, pathlib, sys
H = pathlib.Path(__file__).resolve().parent; R = H.parents[1]
sys.path[:0] = [str(H)]
import torch
import final_runs as fr
graph, kind = fr.load()
def evaluate(setting, file, seed):
    prob = kind[setting](graph[setting], seed)
    prob.net.load_state_dict(torch.load(file, map_location=fr.dev))
    return fr.values(prob, setting)
W = R / 'work' / 'longclause'
out = {s: {i: evaluate(s, W / 'exact' / f'{s}_{i}_5000.pt', i) for i in fr.SEEDS} for s in ('clause4', 'clause')}
(H / 'exact_stored.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
lab = {'clause4': {i: evaluate('clause4', W / f'labels_only_{i}.pt', i) for i in fr.SEEDS}}
(H / 'labels_stored.json').write_text(json.dumps(lab, indent=1), encoding='utf-8')
for n, d in (('exact', out), ('labels alone', lab)):
    for s, e in d.items():
        for i, v in e.items():
            print(n, s, i, '1-Sat %.4f clause %.4f laundering %.4f other %.4f active %.0f both %.0f' % (1 - v['Sat'], v['A_rule'], v['A_pos'], v['A_neg'], v['active'], v['both']))
