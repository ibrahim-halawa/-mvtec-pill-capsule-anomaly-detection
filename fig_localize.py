"""Qualitative localisation figure: original, mask, score map, overlay."""
import numpy as np
from PIL import Image
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import localize as L

PICKS = [('capsule', 'test/crack/000.png'), ('capsule', 'test/poke/002.png'),
         ('pill', 'test/contamination/000.png'), ('pill', 'test/crack/003.png')]

def prep(cat, rel):
    p = '%s/%s' % (cat, rel)
    im = Image.open(p).convert('RGB').resize((L.SIZE, L.SIZE), Image.BILINEAR)
    return p, np.asarray(im)

fig, axes = plt.subplots(len(PICKS), 4, figsize=(7.0, 1.75 * len(PICKS)))
for row, (cat, rel) in enumerate(PICKS):
    d = np.load('feats/%s_r18_%d.npz' % (cat, L.SIZE), allow_pickle=True)
    te = [str(x) for x in d['te_paths']]
    p, img = prep(cat, rel)
    i = te.index(p)
    ps = L.scores_patchcore(d['tr3'], d['te3'][i:i + 1])[0]
    smap = L.upsample(ps)
    m = L.load_mask(L.mask_path(p))
    axes[row, 0].imshow(img); axes[row, 0].set_title('%s: input' % cat, fontsize=7)
    axes[row, 1].imshow(m, cmap='gray'); axes[row, 1].set_title('defect mask', fontsize=7)
    axes[row, 2].imshow(smap, cmap='inferno'); axes[row, 2].set_title('PatchCore score map', fontsize=7)
    axes[row, 3].imshow(img); axes[row, 3].imshow(smap, cmap='inferno', alpha=0.45)
    axes[row, 3].set_title('overlay', fontsize=7)
    for a in axes[row]:
        a.set_xticks([]); a.set_yticks([])
fig.tight_layout(pad=0.4)
fig.savefig('figures/fig3_localization.png', dpi=220)
print('wrote figures/fig3_localization.png')
