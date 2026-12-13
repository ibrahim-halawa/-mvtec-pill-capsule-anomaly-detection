"""Feature-cached harness for MVTec AD pill / capsule anomaly detection on CPU.

  python3 harness.py feats  <cat> <backbone> <res>
  python3 harness.py score  <cat> <backbone> <res> <method> <tag> [coreset] [trainfrac]
  python3 harness.py report
"""
import numpy as np, glob, os, sys, json, time, torch, torchvision
from PIL import Image
torch.set_num_threads(2)

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_CACHE = {}

def backbone(name):
    if name in _CACHE:
        return _CACHE[name]
    if name == 'r18':
        m = torchvision.models.resnet18(weights='IMAGENET1K_V1').eval()
        l2 = torch.nn.Sequential(*list(m.children())[:6])
        l3 = torch.nn.Sequential(*list(m.children())[:7])
    elif name == 'w50':
        m = torchvision.models.wide_resnet50_2(weights='IMAGENET1K_V2').eval()
        l2 = torch.nn.Sequential(*list(m.children())[:6])
        l3 = torch.nn.Sequential(*list(m.children())[:7])
    else:
        raise ValueError(name)
    _CACHE[name] = (l2, l3)
    return _CACHE[name]

def paths(cat):
    tr = sorted(glob.glob(os.path.join(cat, 'train', 'good', '*.png')))
    te = sorted(glob.glob(os.path.join(cat, 'test', '*', '*.png')))
    labels = [0 if '/good/' in p else 1 for p in te]
    dtype = ['good' if '/good/' in p else p.split('/')[-2] for p in te]
    return tr, te, np.array(labels), dtype

def emb_batch(ps, bb, size):
    l2, l3 = backbone(bb)
    out2, out3 = [], []
    for p in ps:
        im = Image.open(p).convert('RGB').resize((size, size), Image.BILINEAR)
        x = torch.tensor(np.asarray(im), dtype=torch.float32).permute(2, 0, 1)[None] / 255.
        x = (x - MEAN) / STD
        with torch.no_grad():
            a = torch.nn.functional.adaptive_avg_pool2d(l2(x), (6, 6))[0]
            b = torch.nn.functional.adaptive_avg_pool2d(l3(x), (6, 6))[0]
        out2.append(a.flatten(1).T.numpy()); out3.append(b.flatten(1).T.numpy())
    return np.stack(out2), np.stack(out3)

def cmd_feats(cat, bb, size):
    f = 'feats/%s_%s_%d.npz' % (cat, bb, size)
    if os.path.exists(f):
        print('exists', f); return
    t0 = time.time()
    tr, te, y, dt = paths(cat)
    tr2, tr3 = emb_batch(tr, bb, size)
    te2, te3 = emb_batch(te, bb, size)
    np.savez_compressed(f, tr2=tr2, tr3=tr3, te2=te2, te3=te3, y=y,
                        dtype=np.array(dt), te_paths=np.array(te))
    print('%s %s %d  train %d test %d  %.0fs  (%.0f ms/img)'
          % (cat, bb, size, len(tr), len(te), time.time() - t0,
             1000 * (time.time() - t0) / (len(tr) + len(te))))

def norm(a):
    return a / (np.linalg.norm(a, axis=2, keepdims=True) + 1e-8)

def cmd_score(cat, bb, size, method, tag, coreset=1.0, trainfrac=1.0, seed=0):
    d = np.load('feats/%s_%s_%d.npz' % (cat, bb, size), allow_pickle=True)
    y = d['y']; dtypes = d['dtype']
    if method == 'patchcore':
        Ftr, Fte = norm(d['tr3']), norm(d['te3'])
    elif method == 'padim':
        Ftr = np.concatenate([d['tr2'], d['tr3']], 2)
        Fte = np.concatenate([d['te2'], d['te3']], 2)
    rs = np.random.RandomState(seed)
    idx = np.arange(len(Ftr))
    if trainfrac < 1.0:
        idx = rs.choice(idx, max(10, int(trainfrac * len(idx))), replace=False)
    Ftr = Ftr[idx]
    t0 = time.time()
    if method == 'patchcore':
        bank = Ftr.reshape(-1, Ftr.shape[2])
        if coreset < 1.0:
            keep = rs.choice(len(bank), max(10, int(coreset * len(bank))), replace=False)
            bank = bank[keep]
        sc = []
        bank_sq = (bank ** 2).sum(1)
        for i in range(len(Fte)):
            q = Fte[i]
            d2 = (q ** 2).sum(1)[:, None] + bank_sq[None, :] - 2.0 * (q @ bank.T)
            sc.append(float(np.sort(d2.min(1))[-5:].mean()))
    else:
        ndim = min(100, Ftr.shape[2])
        sel = rs.choice(Ftr.shape[2], ndim, replace=False)
        X = Ftr[:, :, sel]
        mu = X.mean(0); Xc = X - mu
        cov = np.einsum('npc,npd->pcd', Xc, Xc) / max(1, len(X) - 1)
        tr = np.trace(cov, axis1=1, axis2=2)[:, None, None] / ndim
        cov = 0.99 * cov + 0.01 * np.eye(ndim)[None] * tr
        inv = np.linalg.inv(cov)
        sc = []
        for i in range(len(Fte)):
            e = Fte[i][:, sel] - mu
            sc.append(float(np.einsum('pc,pcd,pd->p', e, inv, e).max()))
    os.makedirs('scores', exist_ok=True)
    full_tag = '%s_%s' % (method, tag) + ('' if seed == 0 else '_s%d' % seed)
    np.savez('scores/%s_%s_%d_%s.npz' % (cat, bb, size, full_tag), score=np.array(sc), y=y,
             dtype=np.array(dtypes))
    print('scored %s %s %d %s  %.0fs  n_train_used=%d' % (cat, bb, size, tag,
                                                          time.time() - t0, len(idx)))

if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'feats':
        cmd_feats(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif c == 'score':
        a = sys.argv
        cmd_score(a[2], a[3], int(a[4]), a[5], a[6],
                  float(a[7]) if len(a) > 7 else 1.0,
                  float(a[8]) if len(a) > 8 else 1.0,
                  int(a[9]) if len(a) > 9 else 0)

def cmd_pot(cat, size=256):
    from numpy.lib.stride_tricks import sliding_window_view
    tr, te, y, dt = paths(cat)
    def sc(p):
        im = Image.open(p).convert('L').resize((size, size), Image.BILINEAR)
        x = np.asarray(im, dtype=np.float32) / 255.
        F = np.fft.fft2(x)
        xp = np.real(np.fft.ifft2(np.exp(1j * np.angle(F))))
        k = 7
        sw = sliding_window_view(xp, (k, k))
        bg = sw.mean(axis=(2, 3))
        r = bg - xp[k // 2:-(k // 2), k // 2:-(k // 2)]
        return float(np.mean(r ** 2))
    s = np.array([sc(p) for p in te])
    np.savez('scores/%s_pot_%d_pot.npz' % (cat, size), score=s, y=y, dtype=np.array(dt))
    print('pot', cat, len(te), 'images')
