"""Five-seed spread of the stochastic configurations (Table 4 in the paper)."""
import numpy as np, glob, csv, subprocess
from sklearn.metrics import roc_auc_score
CFG = [('patchcore', 'full', 1.0, 'PatchCore 192'),
       ('patchcore', 'coreset01', 0.1, 'PatchCore coreset 0.1'),
       ('padim', 'full', 1.0, 'PaDiM 192')]
rows = []
for cat in ('capsule', 'pill'):
    for method, tag, cs, label in CFG:
        for s in range(5):
            subprocess.run(['python3', 'harness.py', 'score', cat, 'r18', '192', method, tag,
                            str(cs), '1.0', str(s)], check=True, stdout=subprocess.DEVNULL)
        vals = []
        for f in sorted(glob.glob('scores/%s_r18_192_%s_%s*.npz' % (cat, method, tag))):
            d = np.load(f, allow_pickle=True)
            vals.append(roc_auc_score(d['y'], d['score']))
        rows.append(dict(category=cat, config=label, seeds=len(vals),
                         mean=float(np.mean(vals)), sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                         min=float(np.min(vals)), max=float(np.max(vals)),
                         values=';'.join('%.3f' % v for v in vals)))
        print('%-8s %-22s mean %.3f sd %.3f' % (cat, label, rows[-1]['mean'], rows[-1]['sd']))
with open('results/seed_variance.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print('wrote results/seed_variance.csv')
