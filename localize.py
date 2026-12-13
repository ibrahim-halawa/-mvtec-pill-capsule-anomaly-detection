"""Pixel-level localisation for PatchCore and PaDiM on MVTec AD pill / capsule.

Score map = per-patch anomaly score on the 6x6 feature grid, bilinearly upsampled to
192x192 and compared with the ground-truth mask (nearest-neighbour resampled).
Reports pooled pixel AUROC and mean per-image pixel AUROC with a bootstrap CI.
"""
import numpy as np, os, sys, json, time
from PIL import Image
from sklearn.metrics import roc_auc_score

SIZE = 192
GRID = 6

def mask_path(test_path):
    cat, split, defect, name = test_path.split('/')
    if defect == 'good':
        return None
    return os.path.join(cat, 'ground_truth', defect, name.replace('.png', '_mask.png'))

def load_mask(p):
    if p is None:
        return np.zeros((SIZE, SIZE), dtype=np.uint8)
    m = Image.open(p).convert('L').resize((SIZE, SIZE), Image.NEAREST)
    return (np.asarray(m) > 127).astype(np.uint8)

def upsample(score_grid):
    a = score_grid.reshape(1, GRID, GRID)
    t = Image.fromarray(((a - a.min()) / (a.max() - a.min() + 1e-9) * 255).astype(np.uint8)[0])
    t = t.resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(t, dtype=np.float32) / 255.0

def scores_patchcore(Ftr, Fte, coreset=1.0, seed=0):
    Ftr = Ftr / (np.linalg.norm(Ftr, axis=2, keepdims=True) + 1e-8)
    Fte = Fte / (np.linalg.norm(Fte, axis=2, keepdims=True) + 1e-8)
    bank = Ftr.reshape(-1, Ftr.shape[2])
    if coreset < 1.0:
        rs = np.random.RandomState(seed)
        bank = bank[rs.choice(len(bank), max(10, int(coreset * len(bank))), replace=False)]
    bsq = (bank ** 2).sum(1)
    out = []
    for i in range(len(Fte)):
        q = Fte[i]
        d2 = (q ** 2).sum(1)[:, None] + bsq[None, :] - 2.0 * (q @ bank.T)
        out.append(np.sqrt(np.maximum(d2.min(1), 0)))
    return np.stack(out)

def scores_padim(tr2, tr3, te2, te3, ndim=100, shrink=0.01, seed=0):
    Ftr = np.concatenate([tr2, tr3], 2); Fte = np.concatenate([te2, te3], 2)
    rs = np.random.RandomState(seed)
    sel = rs.choice(Ftr.shape[2], min(ndim, Ftr.shape[2]), replace=False)
    X = Ftr[:, :, sel]; mu = X.mean(0); Xc = X - mu
    cov = np.einsum('npc,npd->pcd', Xc, Xc) / max(1, len(X) - 1)
    tr = np.trace(cov, axis1=1, axis2=2)[:, None, None] / X.shape[2]
    cov = (1 - shrink) * cov + shrink * np.eye(X.shape[2])[None] * tr
    inv = np.linalg.inv(cov)
    out = []
    for i in range(len(Fte)):
        e = Fte[i][:, sel] - mu
        out.append(np.sqrt(np.maximum(np.einsum('pc,pcd,pd->p', e, inv, e), 0)))
    return np.stack(out)

def evaluate(cat, method):
    d = np.load('feats/%s_r18_%d.npz' % (cat, SIZE), allow_pickle=True)
    if method == 'patchcore':
        ps = scores_patchcore(d['tr3'], d['te3'])
    else:
        ps = scores_padim(d['tr2'], d['tr3'], d['te2'], d['te3'])
    te_paths = d['te_paths']; y = d['y']; dtypes = d['dtype']
    maps, masks = [], []
    for p in te_paths:
        maps.append(upsample(ps[len(maps)]))
        masks.append(load_mask(mask_path(str(p))))
    maps = np.stack(maps); masks = np.stack(masks)
    # pooled pixel AUROC over defective images (masks are empty for good images)
    sel = y == 1
    flat_s = maps[sel].ravel(); flat_m = masks[sel].ravel()
    pooled = float(roc_auc_score(flat_m, flat_s)) if flat_m.max() > 0 else float('nan')
    per_image = []
    for i in np.where(sel)[0]:
        if masks[i].max() > 0 and masks[i].min() == 0:
            per_image.append((i, roc_auc_score(masks[i].ravel(), maps[i].ravel())))
    rng = np.random.RandomState(2024)
    idx = np.arange(len(per_image))
    boots = []
    for _ in range(1000):
        b = rng.choice(idx, len(idx), replace=True)
        vals = [per_image[j][1] for j in b]
        if len(set(vals)) > 1:
            boots.append(np.mean(vals))
    mean_pi = float(np.mean([v for _, v in per_image]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # per defect type, pooled
    per_type = {}
    for t in sorted(set(dtypes)):
        if t == 'good':
            continue
        m = np.array([(dd == t) for dd in dtypes])
        if m.sum() < 5:
            continue
        s2 = maps[m].ravel(); m2 = masks[m].ravel()
        if m2.max() > 0:
            per_type[t] = float(roc_auc_score(m2, s2))
    return dict(category=cat, method=method, pooled_pixel_auroc=pooled,
                mean_image_pixel_auroc=mean_pi, ci_lo=float(lo), ci_hi=float(hi),
                n_defect_images=len(per_image), per_type=per_type), maps, masks, te_paths, y

if __name__ == '__main__':
    import csv
    rows = []
    store = {}
    for cat in ('capsule', 'pill'):
        for meth in ('patchcore', 'padim'):
            t0 = time.time()
            r, maps, masks, paths, y = evaluate(cat, meth)
            store['%s_%s' % (cat, meth)] = (maps, masks, paths, y)
            rows.append(r)
            print('%-8s %-10s pooled pixel AUROC %.3f  mean per-image %.3f [%.3f, %.3f]  n=%d  %.0fs'
                  % (cat, meth, r['pooled_pixel_auroc'], r['mean_image_pixel_auroc'],
                     r['ci_lo'], r['ci_hi'], r['n_defect_images'], time.time() - t0))
            print('   per defect:', {k: round(v, 3) for k, v in r['per_type'].items()})
    with open('results/localization.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['category', 'method', 'pooled_pixel_auroc',
                                          'mean_image_pixel_auroc', 'ci_lo', 'ci_hi',
                                          'n_defect_images', 'per_type'])
        w.writeheader()
        for r in rows:
            r2 = dict(r); r2['per_type'] = json.dumps(r['per_type'])
            w.writerow(r2)
    print('wrote results/localization.csv')
