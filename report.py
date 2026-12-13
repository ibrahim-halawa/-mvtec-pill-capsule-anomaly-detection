"""Aggregate scores into metrics with bootstrap CIs, tables and figures."""
import numpy as np, glob, os, json, csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

RNG = np.random.RandomState(2024)
NB = 1000

def load(cat, tag):
    if tag == 'pot':
        f = 'scores/%s_pot_256_pot.npz' % cat
    else:
        f = 'scores/%s_%s.npz' % (cat, tag)
    d = np.load(f, allow_pickle=True)
    return d['score'], d['y'], list(d['dtype'])

def ci(y, s, fn, nboot=NB):
    v = [fn(y, s)]
    n = len(y); out = []
    for _ in range(nboot):
        i = RNG.randint(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        out.append(fn(y[i], s[i]))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(v[0]), float(lo), float(hi)

def paired(y, s1, s2, nboot=NB):
    d = []
    n = len(y)
    for _ in range(nboot):
        i = RNG.randint(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        d.append(roc_auc_score(y[i], s1[i]) - roc_auc_score(y[i], s2[i]))
    d = np.array(d)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(roc_auc_score(y, s1) - roc_auc_score(y, s2)), float(np.percentile(d, 2.5)), \
        float(np.percentile(d, 97.5)), float(min(1.0, p))

CONFIGS = [
    ('pot',              'POT (training-free)'),
    ('r18_192_patchcore_full',  'PatchCore r18 192'),
    ('r18_192_padim_full',      'PaDiM r18 192'),
    ('r18_192_patchcore_coreset01', 'PatchCore coreset 0.1'),
    ('r18_192_patchcore_half',  'PatchCore half train'),
    ('r18_192_padim_half',      'PaDiM half train'),
    ('r18_256_patchcore_full',  'PatchCore r18 256'),
    ('r18_256_padim_full',      'PaDiM r18 256'),
    ('w50_192_patchcore_full',  'PatchCore w50 192'),
    ('w50_192_padim_full',      'PaDiM w50 192'),
]
rows = []
for cat in ('capsule', 'pill'):
    for tag, name in CONFIGS:
        try:
            s, y, dt = load(cat, tag)
        except FileNotFoundError:
            continue
        a, alo, ahi = ci(y, s, roc_auc_score)
        p, plo, phi = ci(y, s, average_precision_score)
        rows.append(dict(category=cat, config=tag, label=name, n=len(y), n_defect=int(y.sum()),
                         auroc=a, auroc_lo=alo, auroc_hi=ahi,
                         auprc=p, auprc_lo=plo, auprc_hi=phi))
os.makedirs('results', exist_ok=True)
with open('results/metrics.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
for r in rows:
    print('%-8s %-28s AUROC %.3f [%.3f, %.3f]  AUPRC %.3f' %
          (r['category'], r['label'], r['auroc'], r['auroc_lo'], r['auroc_hi'], r['auprc']))

# paired comparisons
pairs = [('r18_192_patchcore_full', 'r18_192_padim_full'),
         ('r18_192_patchcore_full', 'pot'),
         ('r18_192_padim_full', 'pot'),
         ('r18_192_patchcore_full', 'r18_192_patchcore_coreset01'),
         ('r18_192_patchcore_full', 'r18_256_patchcore_full'),
         ('r18_192_padim_full', 'r18_256_padim_full'),
         ('r18_192_patchcore_full', 'r18_192_patchcore_half'),
         ('r18_192_patchcore_full', 'w50_192_patchcore_full'),
         ('r18_192_padim_full', 'w50_192_padim_full')]
prow = []
for cat in ('capsule', 'pill'):
    for a, b in pairs:
        try:
            s1, y, _ = load(cat, a); s2, _, _ = load(cat, b)
        except FileNotFoundError:
            continue
        d, lo, hi, p = paired(y, s1, s2)
        prow.append(dict(category=cat, model_a=a, model_b=b, delta=d, lo=lo, hi=hi, p=p))
        print('paired %-8s %-30s vs %-30s d=%+.3f [%+.3f, %+.3f] p=%.3f'
              % (cat, a, b, d, lo, hi, p))
with open('results/paired.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(prow[0].keys())); w.writeheader(); w.writerows(prow)

# per-defect-type AUROC
drows = []
for cat in ('capsule', 'pill'):
    for tag, name in [('pot', 'POT'), ('r18_192_patchcore_full', 'PatchCore'),
                      ('r18_192_padim_full', 'PaDiM')]:
        s, y, dt = load(cat, tag)
        dts = sorted(set(dt))
        for t in dts:
            if t == 'good':
                continue
            m = np.array([(d == 'good') or (d == t) for d in dt])
            yy = y[m]
            if yy.sum() < 5:
                continue
            a = roc_auc_score(yy, s[m])
            drows.append(dict(category=cat, method=name, defect=t, n_defect=int(yy.sum()), auroc=a))
with open('results/by_defect.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(drows[0].keys())); w.writeheader(); w.writerows(drows)
print('defect types:', sorted(set((d['category'], d['defect']) for d in drows)))

# ---- figures
import pandas as pd
M = pd.DataFrame(rows); D = pd.DataFrame(drows)
os.makedirs('figures', exist_ok=True)
main_tags = ['pot', 'r18_192_patchcore_full', 'r18_192_padim_full']
labels = {'pot': 'POT\n(training-free)', 'r18_192_patchcore_full': 'PatchCore\n(r18, 192 px)',
          'r18_192_padim_full': 'PaDiM\n(r18, 192 px)'}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, cat in zip(axes, ('capsule', 'pill')):
    sub = M[(M.category == cat) & (M.config.isin(main_tags))].set_index('config').loc[main_tags]
    x = np.arange(len(sub))
    ax.bar(x, sub.auroc, yerr=[sub.auroc - sub.auroc_lo, sub.auroc_hi - sub.auroc],
           capsize=4, color=['#9aa5b1', '#2f6f9f', '#7a4f9e'])
    ax.set_xticks(x); ax.set_xticklabels([labels[t] for t in sub.index], fontsize=7)
    ax.axhline(0.5, ls=':', c='k', lw=0.8)
    ax.set_title(cat, fontsize=9); ax.set_ylim(0.2, 1.0)
axes[0].set_ylabel('image AUROC', fontsize=8)
fig.tight_layout(); fig.savefig('figures/fig1_main_auroc.png', dpi=200); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
for ax, cat in zip(axes, ('capsule', 'pill')):
    sub = D[(D.category == cat) & (D.method != 'POT')]
    types = sorted(sub.defect.unique())
    x = np.arange(len(types)); w = 0.38
    for i, meth in enumerate(['PatchCore', 'PaDiM']):
        v = [sub[(sub.method == meth) & (sub.defect == t)].auroc.values for t in types]
        v = [float(a[0]) if len(a) else np.nan for a in v]
        ax.bar(x + (i - 0.5) * w, v, w, label=meth)
    ax.set_xticks(x); ax.set_xticklabels(types, rotation=45, ha='right', fontsize=7)
    ax.set_title(cat, fontsize=9); ax.axhline(0.5, ls=':', c='k', lw=0.8); ax.set_ylim(0, 1.05)
axes[0].set_ylabel('AUROC within defect type', fontsize=8)
axes[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig('figures/fig2_by_defect.png', dpi=200); plt.close(fig)

# ---- tables (markdown + latex from the same csv)
def fmt(r):
    return '%.3f [%.3f, %.3f]' % (r['auroc'], r['auroc_lo'], r['auroc_hi'])
with open('results/tables.md', 'w') as f:
    f.write('### Table 1. Image-level AUROC with 95% bootstrap CIs (1000 resamples)\n\n')
    f.write('| Category | Model | n test | n defect | AUROC [95% CI] | AUPRC |\n|---|---|---|---|---|---|\n')
    for r in rows:
        f.write('| %s | %s | %d | %d | %s | %.3f |\n' % (r['category'], r['label'], r['n'],
                                                         r['n_defect'], fmt(r), r['auprc']))
    f.write('\n### Table 2. Paired bootstrap differences in AUROC\n\n')
    f.write('| Category | A | B | dAUROC [95% CI] | p |\n|---|---|---|---|---|\n')
    for r in prow:
        f.write('| %s | %s | %s | %+.3f [%+.3f, %+.3f] | %.3f |\n' %
                (r['category'], r['model_a'], r['model_b'], r['delta'], r['lo'], r['hi'], r['p']))
    f.write('\n### Table 3. AUROC within each defect type\n\n')
    f.write('| Category | Defect | n | PatchCore | PaDiM |\n|---|---|---|---|---|\n')
    for cat in ('capsule', 'pill'):
        for t in sorted(D[D.category == cat].defect.unique()):
            row = [D[(D.category == cat) & (D.defect == t) & (D.method == m)] for m in
                   ('PatchCore', 'PaDiM')]
            if not len(row[0]):
                continue
            f.write('| %s | %s | %d | %.3f | %.3f |\n' %
                    (cat, t, int(row[0].n_defect.iloc[0]),
                     row[0].auroc.iloc[0], row[1].auroc.iloc[0] if len(row[1]) else float('nan')))
print('wrote results/ and figures/')
