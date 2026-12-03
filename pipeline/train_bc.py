#!/usr/bin/env python
"""Fine-tune MMSeaIce on egg-code proportions: models B, C, D and the ablation F."""
import os, sys, glob, json, math, time, pickle, argparse
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_a_mmseaice import (load_checkpoint, prep_inputs, prep_reference, Scores,
                                 N_CLASSES, MASK, FLOE_NAMES, SOD_NAMES)

N_STAGE, N_FLOE = 5, 6
N_ORD = 5
JOINT_VARIANTS = ('C', 'D', 'F')
CHART_NAMES = {'SOD': ['water'] + [SOD_NAMES[i] for i in range(1, 6)],
               'FLOE': ['water'] + [FLOE_NAMES[i] for i in range(1, 7)],
               'JOINT': ['water'] + [f'{SOD_NAMES[s]}/{FLOE_NAMES[f]}' for s in range(1, 6) for f in range(1, 7)]}

# model
def load_base(mmseaice, checkpoint):
    state, opts, _ = load_checkpoint(checkpoint)
    for k, v in dict(n_classes=N_CLASSES, conv_kernel_size=(3, 3), conv_stride_rate=(1, 1),
                     conv_dilation_rate=(1, 1), conv_padding=(1, 1), conv_padding_style='zeros').items():
        opts.setdefault(k, v)
    sys.path.insert(0, mmseaice)
    from unet import UNet_regression
    base = UNet_regression(opts)
    base.load_state_dict(state)
    return base, opts


class PropNet(nn.Module):
    """MMSeaIce UNet body with proportion outputs."""
    def __init__(self, base, variant):
        super().__init__()
        self.base, self.variant = base, variant
        if variant in ('C', 'D'):
            ws, bs = base.sod_feature_map.feature_out.weight.data, base.sod_feature_map.feature_out.bias.data
            wf, bf = base.floe_feature_map.feature_out.weight.data, base.floe_feature_map.feature_out.bias.data
            W, B = [ws[0] + wf[0]], [bs[0] + bf[0]]
            for s in range(1, N_STAGE + 1):
                for f in range(1, N_FLOE + 1):
                    W.append(ws[s] + wf[f]); B.append(bs[s] + bf[f])
            self.joint_head = nn.Conv2d(ws.shape[1], len(W), 1)
            self.joint_head.weight.data = torch.stack(W).clone()
            self.joint_head.bias.data = torch.stack(B).clone()
        elif variant == 'F':
            ws, bs = base.sod_feature_map.feature_out.weight.data, base.sod_feature_map.feature_out.bias.data
            wf, bf = base.floe_feature_map.feature_out.weight.data, base.floe_feature_map.feature_out.bias.data
            W = [ws[k] for k in range(1 + N_STAGE)]
            B = [bs[k] for k in range(1 + N_STAGE)]
            for s in range(N_STAGE):
                W += [wf[f] for f in range(1, N_FLOE + 1)]; B += [bf[f] for f in range(1, N_FLOE + 1)]
            self.fact_head = nn.Conv2d(ws.shape[1], len(W), 1)
            self.fact_head.weight.data = torch.stack(W).clone()
            self.fact_head.bias.data = torch.stack(B).clone()

    def features(self, x):
        b = self.base
        xc = [b.input_block(x)]
        for blk in b.contract_blocks:
            xc.append(blk(xc[-1]))
        xe, up = b.bridge(xc[-1]), len(xc)
        for blk in b.expand_blocks:
            xe = blk(xe, xc[up - 1]); up -= 1
        return xe

    def forward(self, x, want_joint=False):
        h = self.features(x)
        out = {'SIC': self.base.regression_layer(h.permute(0, 2, 3, 1))[..., 0]}
        if self.variant in JOINT_VARIANTS:
            if self.variant == 'F':
                z = self.fact_head(h).float()
                ws = torch.softmax(z[:, :1 + N_STAGE], 1)
                fs = torch.softmax(z[:, 1 + N_STAGE:].unflatten(1, (N_STAGE, N_FLOE)), 2)
                pj = torch.cat([ws[:, :1], (ws[:, 1:, None] * fs).flatten(1, 2)], 1)
            else:
                pj = torch.softmax(self.joint_head(h).float(), 1)
            pairs = pj[:, 1:].unflatten(1, (N_STAGE, N_FLOE))
            out['JOINT'] = pj
            out['SOD'] = torch.cat([pj[:, :1], pairs.sum(2)], 1)
            out['FLOE'] = torch.cat([pj[:, :1], pairs.sum(1)], 1)
        else:
            ps = torch.softmax(self.base.sod_feature_map(h)[:, :1 + N_STAGE].float(), 1)
            pf = torch.softmax(self.base.floe_feature_map(h)[:, :1 + N_FLOE].float(), 1)
            out['SOD'], out['FLOE'] = ps, pf
            if want_joint:
                water = 0.5 * (ps[:, :1] + pf[:, :1])
                sn = ps[:, 1:] / ps[:, 1:].sum(1, keepdim=True).clamp_min(1e-6)
                fn = pf[:, 1:] / pf[:, 1:].sum(1, keepdim=True).clamp_min(1e-6)
                pairs = (1 - water)[:, :, None] * sn[:, :, None] * fn[:, None]
                out['JOINT'] = torch.cat([water, pairs.flatten(1, 2)], 1)
        return out

# egg-code targets and polygon losses
def poly_targets(ct, joint, pairing_unrec, max_unknown):
    """Per-polygon target distributions (normalised over water + known classes) and usable masks."""
    ct = np.asarray(ct, np.float32); joint = np.asarray(joint, np.float32)
    water = (1 - ct)[:, None]
    sets = {'SOD': (np.concatenate([water, joint[:, 1:, :].sum(2)], 1), joint[:, 0, :].sum(1)),
            'FLOE': (np.concatenate([water, joint[:, :, 1:].sum(1)], 1), joint[:, :, 0].sum(1)),
            'JOINT': (np.concatenate([water, joint[:, 1:, 1:].reshape(len(ct), -1)], 1),
                      joint[:, 0, :].sum(1) + joint[:, 1:, 0].sum(1))}
    out = {'ct': torch.from_numpy(ct), 'pairing_unrec': torch.from_numpy(np.asarray(pairing_unrec, bool))}
    for name, (t, unknown) in sets.items():
        s = t.sum(1, keepdims=True)
        out[name] = torch.from_numpy(t / np.maximum(s, 1e-6))
        out[name + '_use'] = torch.from_numpy((unknown <= max_unknown) & (s[:, 0] > 1e-6))
    return out


def poly_means(prob, poly):
    """prob (B,K,H,W), poly (B,H,W) long, -1 = ignore -> polygon ids, mean prob (U,K), pixels (U,)"""
    m = poly >= 0
    if not m.any():
        return None
    pr = prob.permute(0, 2, 3, 1)[m]
    uniq, inv = torch.unique(poly[m], return_inverse=True)
    sums = torch.zeros(len(uniq), pr.shape[1], device=pr.device, dtype=pr.dtype).index_add_(0, inv, pr)
    cnt = torch.bincount(inv, minlength=len(uniq)).to(pr.dtype)
    return uniq, sums / cnt[:, None], cnt


def kl_loss(pbar, cnt, t, use, eps=1e-6):
    kl = (t * (torch.log(t + eps) - torch.log(pbar + eps))).sum(1)
    w = cnt * use.to(cnt.dtype)
    return (kl * w).sum() / w.sum().clamp_min(1.0)


def emd_loss(pbar, cnt, t, use, eps=1e-6):
    """Squared EMD over floe classes within each stage (Hou et al. 2016)."""
    p = pbar[:, 1:].unflatten(1, (N_STAGE, N_FLOE))[:, :, :N_ORD]
    q = t[:, 1:].unflatten(1, (N_STAGE, N_FLOE))[:, :, :N_ORD]
    ws = q.sum(2)
    p = p / p.sum(2, keepdim=True).clamp_min(eps)
    q = q / ws[..., None].clamp_min(eps)
    emd = ((p.cumsum(2) - q.cumsum(2)) ** 2).sum(2)
    per_poly = (emd * ws).sum(1) / ws.sum(1).clamp_min(eps)
    w = cnt * use.to(cnt.dtype) * (ws.sum(1) > eps).to(cnt.dtype)
    return (per_poly * w).sum() / w.sum().clamp_min(1.0)


def scatter_logsumexp(x, inv, U):
    """logsumexp of the rows of x (N,K) grouped by inv (N,) into U groups -> (U,K)."""
    mx = torch.full((U, x.shape[1]), -float('inf'), device=x.device, dtype=x.dtype)
    mx = mx.scatter_reduce(0, inv[:, None].expand_as(x), x, reduce='amax', include_self=True)
    mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
    s = torch.zeros_like(mx).index_add_(0, inv, (x - mx[inv]).exp())
    return mx + torch.log(s.clamp_min(1e-30))


def ot_loss(prob, poly, target, use, eps, iters, hard):
    """OT pseudo-labels per polygon (variant D), after LLP-Co."""
    m = poly >= 0
    idx = poly[m]
    keep = use[idx]
    if not keep.any():
        return None
    idx = idx[keep]
    pr = prob.permute(0, 2, 3, 1)[m][keep]
    uniq, inv = torch.unique(idx, return_inverse=True)
    U = len(uniq)
    t = target[uniq]
    logt = torch.where(t > 0, torch.log(t.clamp_min(1e-12)), torch.full_like(t, -1e4))
    logn = torch.log(torch.bincount(inv, minlength=U).to(pr.dtype))[:, None]
    with torch.no_grad():
        logQ = torch.log(pr.detach().clamp_min(1e-12)) / eps
        for _ in range(iters):
            logQ = logQ + (logt + logn - scatter_logsumexp(logQ, inv, U))[inv]
            logQ = logQ - torch.logsumexp(logQ, 1, keepdim=True)
        Q = logQ.exp()
        if hard:
            Q = F.one_hot(Q.argmax(1), Q.shape[1]).to(pr.dtype)
    return -(Q * torch.log(pr.clamp_min(1e-6))).sum(1).mean()


def compute_loss(out, sic, poly, tg, variant, weights, ot=None):
    m = sic != MASK
    l_sic = F.mse_loss(out['SIC'].float()[m], sic[m].float()) if m.any() else out['SIC'].sum() * 0
    parts, total = {'SIC': l_sic}, weights['SIC'] * l_sic
    for c in ['SOD', 'FLOE'] + (['JOINT'] if variant in JOINT_VARIANTS else []):
        need_emd = c == 'JOINT' and weights.get('EMD', 0) > 0
        if weights.get(c, 0) == 0 and not need_emd:
            continue
        r = poly_means(out[c], poly)
        if r is None:
            continue
        uniq, pbar, cnt = r
        if weights.get(c, 0) > 0:
            parts[c] = kl_loss(pbar, cnt, tg[c][uniq], tg[c + '_use'][uniq])
            total = total + weights[c] * parts[c]
        if need_emd:
            parts['EMD'] = emd_loss(pbar, cnt, tg['JOINT'][uniq], tg['JOINT_use'][uniq])
            total = total + weights['EMD'] * parts['EMD']
    if variant == 'D' and ot is not None:
        l = ot_loss(out['JOINT'], poly, tg['JOINT'], tg['JOINT_use'], **ot)
        if l is not None:
            parts['OT'] = l
            total = total + weights['OT'] * l
    return total, {k: float(v) for k, v in parts.items()}

# cache: training scenes -> one pickle
def _downsample(a, d):
    return F.interpolate(torch.from_numpy(a.astype(np.float32))[None, None], scale_factor=1 / d,
                         mode='nearest')[0, 0].numpy()


def _fit(img, shape, fill):
    out = np.full(shape, fill, img.dtype)
    h, w = min(shape[0], img.shape[0]), min(shape[1], img.shape[1])
    out[:h, :w] = img[:h, :w]
    return out


def cache_one(job):
    key, rtt_path, tgt_path, opts = job
    torch.set_num_threads(1)
    import xarray as xr
    try:
        with xr.open_dataset(rtt_path, engine='h5netcdf') as scene:
            scene.attrs.setdefault('scene_id', key)
            x, size = prep_inputs(scene, opts)
            sic = scene['SIC'].values
        if np.issubdtype(sic.dtype, np.floating):
            sic = np.where(np.isnan(sic), MASK, sic)
        t = np.load(tgt_path)
        poly = t['poly'].astype(np.int32)
        if poly.shape != tuple(size):
            poly = _fit(poly, tuple(size), -1)
        d = opts['down_sample_scale']
        sic_d, poly_d = _downsample(sic, d).astype(np.uint8), _downsample(poly, d).astype(np.int32)
        x = x[0]
        n_nan = int(torch.isnan(x).sum())
        x = torch.nan_to_num(x).numpy().astype(np.float16)
        assert x.shape[1:] == sic_d.shape == poly_d.shape, (x.shape, sic_d.shape, poly_d.shape)
        return dict(key=key, x=x, sic=sic_d, poly=poly_d, ct=t['ct'], joint=t['joint'],
                    pairing_unrec=t['pairing_unrec'], n_nan=n_nan)
    except Exception as e:
        return dict(key=key, error=repr(e))


def run_cache(a):
    _, opts, _ = load_checkpoint(a.checkpoint)
    rtt = {os.path.basename(p).replace('_prep.nc', ''): p for p in glob.glob(os.path.join(a.rtt_train, '*_prep.nc'))}
    tgt = {os.path.basename(p)[:-4]: p for p in glob.glob(os.path.join(a.targets, '*.npz'))}
    keys = sorted(set(rtt) & set(tgt))[:a.limit] if a.limit else sorted(set(rtt) & set(tgt))
    print(f'{len(rtt)} RTT scenes, {len(tgt)} target files, {len(keys)} matched; {a.workers} workers', flush=True)
    # full opts are not picklable
    prep_opts = {k: opts[k] for k in ['train_variables', 'loader_upsampling', 'loader_downsampling',
                                      'latitude', 'longitude', 'down_sample_scale'] if k in opts}
    jobs = [(k, rtt[k], tgt[k], prep_opts) for k in keys]
    res, t0 = [], time.time()
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(cache_one, jobs), 1):
            if 'error' in r:
                print('[FAIL]', r['key'], r['error'], flush=True)
            else:
                res.append(r)
            if i % 25 == 0 or i == len(jobs):
                print(f'  {i}/{len(jobs)} scenes, {(time.time() - t0) / 60:.1f} min', flush=True)
    res.sort(key=lambda r: r['key'])
    offset, polys = 0, []
    for r in res:
        p = r['poly'].copy(); p[p >= 0] += offset
        polys.append(p); offset += len(r['ct'])
    cache = dict(keys=[r['key'] for r in res], x=[r['x'] for r in res], sic=[r['sic'] for r in res], poly=polys,
                 ct=np.concatenate([r['ct'] for r in res]), joint=np.concatenate([r['joint'] for r in res]),
                 pairing_unrec=np.concatenate([r['pairing_unrec'] for r in res]),
                 down_sample_scale=opts['down_sample_scale'])
    with open(a.out, 'wb') as fh:
        pickle.dump(cache, fh, protocol=5)
    gb = sum(x.nbytes for x in cache['x']) / 1e9
    print(f'saved {a.out}: {len(res)} scenes, {offset} polygons, inputs {gb:.1f} GB, '
          f'NaNs replaced: {sum(r["n_nan"] for r in res)}; scene size e.g. {res[0]["sic"].shape}')

# train
def crop(cache, s, y0, x0, p, flip=(False, False)):
    x, sic, poly = cache['x'][s], cache['sic'][s], cache['poly'][s]
    xp, sp, pp = x[:, y0:y0 + p, x0:x0 + p], sic[y0:y0 + p, x0:x0 + p], poly[y0:y0 + p, x0:x0 + p]
    if sp.shape != (p, p):
        xp = np.pad(xp, ((0, 0), (0, p - sp.shape[0]), (0, p - sp.shape[1])))
        sp = _fit(sp, (p, p), MASK); pp = _fit(pp, (p, p), -1)
    if flip[0]: xp, sp, pp = xp[:, ::-1], sp[::-1], pp[::-1]
    if flip[1]: xp, sp, pp = xp[:, :, ::-1], sp[:, ::-1], pp[:, ::-1]
    return (torch.from_numpy(np.ascontiguousarray(xp, np.float32)),
            torch.from_numpy(np.ascontiguousarray(sp).astype(np.int64)),
            torch.from_numpy(np.ascontiguousarray(pp).astype(np.int64)))


class Patches(torch.utils.data.Dataset):
    """Random patches from random training scenes."""
    def __init__(self, cache, ids, patch, length):
        self.cache, self.ids, self.p, self.length = cache, ids, patch, length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        for _ in range(20):
            s = self.ids[int(torch.randint(len(self.ids), (1,)))]
            H, W = self.cache['sic'][s].shape
            y0 = int(torch.randint(max(H - self.p, 0) + 1, (1,)))
            x0 = int(torch.randint(max(W - self.p, 0) + 1, (1,)))
            if (self.cache['poly'][s][y0:y0 + self.p, x0:x0 + self.p] >= 0).mean() >= 0.1:
                break
        return crop(self.cache, s, y0, x0, self.p, tuple(bool(b) for b in torch.rand(2) < 0.5))


def run_train(a):
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    t0 = time.time()
    with open(a.cache, 'rb') as fh:
        cache = pickle.load(fh)
    print(f'cache: {len(cache["keys"])} scenes loaded in {time.time() - t0:.0f} s', flush=True)
    base, opts = load_base(a.mmseaice, a.checkpoint)
    net = PropNet(base, a.variant).to(dev)
    tg = {k: v.to(dev) for k, v in poly_targets(cache['ct'], cache['joint'], cache['pairing_unrec'],
                                                a.max_unknown).items()}
    for c in ['SOD', 'FLOE', 'JOINT']:
        print(f'  {c}: {int(tg[c + "_use"].sum())}/{len(tg["ct"])} polygons usable', flush=True)

    n = len(cache['keys'])
    perm = np.random.default_rng(0).permutation(n)
    n_val = max(1, int(round(n * a.val_frac)))
    val_ids, train_ids = sorted(perm[:n_val].tolist()), sorted(perm[n_val:].tolist())
    if a.service != 'ALL':
        tag = '_' + a.service.lower()
        val_ids = [i for i in val_ids if tag in cache['keys'][i]]
        train_ids = [i for i in train_ids if tag in cache['keys'][i]]
        print(f'service {a.service} only', flush=True)
    rng = np.random.default_rng(1)
    val = []
    for _ in range(a.val_patches):
        s = val_ids[rng.integers(len(val_ids))]
        H, W = cache['sic'][s].shape
        val.append(crop(cache, s, int(rng.integers(max(H - a.patch, 0) + 1)), int(rng.integers(max(W - a.patch, 0) + 1)), a.patch))
    print(f'{len(train_ids)} training scenes, {len(val_ids)} validation scenes', flush=True)

    dl = torch.utils.data.DataLoader(Patches(cache, train_ids, a.patch, a.iters * a.batch), batch_size=a.batch,
                                     num_workers=a.workers, pin_memory=True, drop_last=True,
                                     persistent_workers=a.workers > 0)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: min(1.0, (it + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(it, a.iters) / a.iters)))
    weights = dict(SIC=a.w_sic, SOD=a.w_marg, FLOE=a.w_marg, JOINT=a.w_joint, OT=a.w_ot, EMD=a.w_emd)
    if a.w_emd > 0 and a.variant not in JOINT_VARIANTS:
        sys.exit('--w-emd needs a joint variant (C, D or F)')
    ot = dict(eps=a.ot_eps, iters=a.ot_iters, hard=a.ot_hard) if a.variant == 'D' else None
    os.makedirs(a.out, exist_ok=True)
    amp = dict(device_type='cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda')

    def validate():
        net.eval(); tot, parts = 0.0, {}
        with torch.no_grad():
            for i in range(0, len(val), a.batch):
                x, sic, poly = (torch.stack(z).to(dev) for z in zip(*val[i:i + a.batch]))
                with torch.autocast(**amp):
                    out = net(x)
                l, p = compute_loss(out, sic, poly, tg, a.variant, weights, ot)
                tot += float(l)
                for k, v in p.items(): parts[k] = parts.get(k, 0) + v
        net.train(); nb = math.ceil(len(val) / a.batch)
        return tot / nb, {k: round(v / nb, 4) for k, v in parts.items()}

    history, best = [], float('inf')
    v0, p0 = validate()
    print(f'iter 0  val loss {v0:.4f} {p0}', flush=True)
    history.append(dict(iter=0, val=v0, val_parts=p0))
    net.train(); t_start, run = time.time(), {}
    for it, (x, sic, poly) in enumerate(dl, 1):
        x, sic, poly = x.to(dev, non_blocking=True), sic.to(dev, non_blocking=True), poly.to(dev, non_blocking=True)
        with torch.autocast(**amp):
            out = net(x)
        loss, parts = compute_loss(out, sic, poly, tg, a.variant, weights, ot)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step(); sched.step()
        for k, v in parts.items(): run[k] = run.get(k, 0) + v
        if it % a.log_every == 0:
            el = time.time() - t_start
            print(f'iter {it}/{a.iters}  {el / it:.3f} s/iter  eta {(a.iters - it) * el / it / 60:.1f} min  '
                  f'train {{{", ".join(f"{k}: {v / a.log_every:.4f}" for k, v in run.items())}}}', flush=True)
            run = {}
        if it % a.eval_every == 0 or it == a.iters:
            v, p = validate()
            history.append(dict(iter=it, val=v, val_parts=p, minutes=(time.time() - t_start) / 60))
            ck = dict(model=net.state_dict(), variant=a.variant, iter=it, val=v, args=vars(a))
            torch.save(ck, os.path.join(a.out, 'last.pt'))
            tag = ''
            if v < best:
                best = v; torch.save(ck, os.path.join(a.out, 'best.pt')); tag = '  (best, saved)'
            print(f'iter {it}  val loss {v:.4f} {p}{tag}', flush=True)
            with open(os.path.join(a.out, 'history.json'), 'w') as fh:
                json.dump(history, fh, indent=1)
    el = time.time() - t_start
    print(f'done: {a.iters} iterations in {el / 60:.1f} min ({el / a.iters:.3f} s/iter); '
          f'10k iterations would take ~{el / a.iters * 10000 / 60:.0f} min. best val {best:.4f}')

# eval
def run_eval(a):
    import xarray as xr
    dev = torch.device(a.device)
    base, opts = load_base(a.mmseaice, a.checkpoint)
    variant = a.variant
    net = PropNet(base, variant)
    if a.model:
        ck = torch.load(a.model, map_location='cpu', weights_only=False)
        net.load_state_dict(ck['model'])
        print(f'loaded {a.model} (variant {ck["variant"]}, iter {ck["iter"]})', flush=True)
    elif variant != 'A':
        sys.exit('--model is needed for variants B and C')
    net.to(dev).eval()
    d = opts['down_sample_scale']
    files = sorted(glob.glob(os.path.join(a.rtt_test, '*_prep.nc')))
    scores = {'ALL': Scores(), 'CIS': Scores(), 'DMI': Scores()}
    scores2 = {'ALL': Scores(), 'CIS': Scores(), 'DMI': Scores()}
    per_scene, comp, sharp, poly_rows = {}, {}, {}, []
    import pandas as pd
    if a.save_dir:
        os.makedirs(os.path.join(a.save_dir, 'maps'), exist_ok=True)
    for f in files:
        key = os.path.basename(f).replace('_prep.nc', '')
        svc = 'CIS' if '_cis' in key else 'DMI'
        with xr.open_dataset(f, engine='h5netcdf') as scene, \
             xr.open_dataset(f.replace('_prep.nc', '_prep_reference.nc'), engine='h5netcdf') as ref:
            x, size = prep_inputs(scene, opts)
            true = prep_reference(ref, opts, size)
        with torch.no_grad():
            out = net(x.to(dev), want_joint=True)
        pred = {'SIC': torch.clamp(torch.round(F.interpolate(out['SIC'][:, None].float(), size=size, mode='nearest')), 0, N_CLASSES['SIC'])[0, 0],
                'SOD': torch.argmax(F.interpolate(out['SOD'], size=size, mode='nearest'), 1)[0],
                'FLOE': torch.argmax(F.interpolate(out['FLOE'], size=size, mode='nearest'), 1)[0]}
        # water only where predicted SIC is 0
        ice = pred['SIC'] > 0
        pred2 = {'SIC': pred['SIC'],
                 'SOD': torch.where(ice, 1 + torch.argmax(F.interpolate(out['SOD'][:, 1:], size=size, mode='nearest'), 1)[0], 0),
                 'FLOE': torch.where(ice, 1 + torch.argmax(F.interpolate(out['FLOE'][:, 1:], size=size, mode='nearest'), 1)[0], 0)}
        pred = {c: v.cpu().numpy().astype(np.uint8) for c, v in pred.items()}
        pred2 = {c: v.cpu().numpy().astype(np.uint8) for c, v in pred2.items()}
        for s in ('ALL', svc):
            scores[s].add(true, pred)
            scores2[s].add(true, pred2)

        tf = os.path.join(a.targets, key + '.npz')
        if not os.path.exists(tf):
            print(f'  {key}  (no egg-code targets)', flush=True); continue
        t = np.load(tf)
        hw = tuple(out['SOD'].shape[2:])
        poly = _fit(_downsample(_fit(t['poly'].astype(np.int32), tuple(size), -1), d).astype(np.int64), hw, -1)
        tg = poly_targets(t['ct'], t['joint'], t['pairing_unrec'], a.max_unknown)
        poly_t = torch.from_numpy(poly)[None].to(dev)
        per_scene[key] = {'service': svc}

        ctmap = tg['ct'].to(dev)[poly_t[0].clamp_min(0)]
        icepix = (poly_t[0] >= 0) & (ctmap > 0) & (out['SIC'][0].float() >= 0.5)
        for c in ['SOD', 'FLOE']:
            pr = out[c][0].float()
            ice_c = pr[1:] / pr[1:].sum(0, keepdim=True).clamp_min(1e-6)
            mp = ice_c.max(0).values[icepix]
            ent = (-(ice_c * ice_c.clamp_min(1e-9).log()).sum(0) / math.log(ice_c.shape[0]))[icepix]
            for s in ('ALL', svc):
                acc = sharp.setdefault(s, {}).setdefault(c, [0.0, 0.0, 0])
                acc[0] += float(mp.sum()); acc[1] += float(ent.sum()); acc[2] += int(mp.numel())

        if a.save_dir:
            ps, pf, sic_low = out['SOD'][0].float().cpu(), out['FLOE'][0].float().cpu(), out['SIC'][0].float().cpu()
            is_ice = sic_low >= 0.5
            si = ps[1:] / ps[1:].sum(0, keepdim=True).clamp_min(1e-6)
            fi = pf[1:] / pf[1:].sum(0, keepdim=True).clamp_min(1e-6)
            np.savez_compressed(os.path.join(a.save_dir, 'maps', key + '.npz'),
                                sar=x[0, 0].numpy().astype(np.float16), sic=sic_low.numpy().astype(np.float16),
                                sod_cls=torch.where(is_ice, 1 + si.argmax(0), 0).numpy().astype(np.uint8),
                                floe_cls=torch.where(is_ice, 1 + fi.argmax(0), 0).numpy().astype(np.uint8),
                                cake=fi[0].numpy().astype(np.float16), floe_maxp=fi.max(0).values.numpy().astype(np.float16),
                                poly=poly.astype(np.int32), ct=tg['ct'].numpy(), egg_sod=tg['SOD'].numpy(),
                                egg_floe=tg['FLOE'].numpy(), use_sod=tg['SOD_use'].numpy(), use_floe=tg['FLOE_use'].numpy())

        for c in ['SOD', 'FLOE', 'JOINT']:
            r = poly_means(out[c].float(), poly_t)
            if r is None: continue
            uniq, pbar, cnt = (z.cpu() for z in r)
            tt, use = tg[c][uniq], tg[c + '_use'][uniq]
            ct, unrec = tg['ct'][uniq], tg['pairing_unrec'][uniq]
            ok = use & (ct > 0) & (tt[:, 1:].sum(1) > 0)
            e = tt[:, 1:] / tt[:, 1:].sum(1, keepdim=True).clamp_min(1e-6)
            p = pbar[:, 1:] / pbar[:, 1:].sum(1, keepdim=True).clamp_min(1e-6)
            l1 = (e - p).abs().sum(1)
            w = cnt * ct * ok
            per_scene[key][c] = {g: [float((l1 * w * m).sum()), float((w * m).sum())]
                                 for g, m in [('all', torch.ones_like(ok)), ('pairing_unrecoverable', unrec),
                                              ('pairing_recoverable', ~unrec)]}
            for s in ('ALL', svc):
                cc = comp.setdefault(s, {}).setdefault(c, {'egg': np.zeros(tt.shape[1] - 1), 'pred': np.zeros(tt.shape[1] - 1)})
                cc['egg'] += (e * w[:, None]).sum(0).numpy(); cc['pred'] += (p * w[:, None]).sum(0).numpy()
            if a.save_dir:
                df = pd.DataFrame(dict(key=key, service=svc, poly=uniq.numpy(), pixels=cnt.numpy(), ct=ct.numpy(),
                                       unrec=unrec.numpy(), chart=c, ok=ok.numpy(), l1=l1.numpy(),
                                       n_cls=(e > 0.05).sum(1).numpy(), egg_dom=e.argmax(1).numpy() + 1,
                                       egg_dom_share=e.max(1).values.numpy(), pred_dom=p.argmax(1).numpy() + 1))
                if c != 'JOINT':
                    for k in range(e.shape[1]):
                        df[f'e{k + 1}'] = e[:, k].numpy(); df[f'p{k + 1}'] = p[:, k].numpy()
                poly_rows.append(df)
        print(f'  {key}', flush=True)

    result = {'variant': variant, 'model': a.model,
              'official': {s: sc.result() for s, sc in scores.items() if sc.r2[0] > 0},
              'official_icecond': {s: sc.result() for s, sc in scores2.items() if sc.r2[0] > 0},
              'composition_L1': summarise_l1(per_scene),
              'composition': {s: {c: {CHART_NAMES[c][k + 1]: {'egg_%': round(100 * v['egg'][k] / v['egg'].sum(), 1),
                                                               'pred_%': round(100 * v['pred'][k] / v['pred'].sum(), 1)}
                                      for k in range(len(v['egg']))} for c, v in cc.items()} for s, cc in comp.items()},
              'sharpness': {s: {c: {'mean_max_prob': v[0] / v[2], 'mean_norm_entropy': v[1] / v[2]}
                                for c, v in cs.items() if v[2]} for s, cs in sharp.items()},
              'per_scene': per_scene}
    with open(a.out, 'w') as fh:
        json.dump(result, fh, indent=1)
    if a.save_dir and poly_rows:
        pd.concat(poly_rows).to_csv(os.path.join(a.save_dir, 'polygons.csv.gz'), index=False)
    print_result(result)
    print('\nsaved', a.out)


def summarise_l1(per_scene, keys=None):
    out = {}
    for svc in ['ALL', 'CIS', 'DMI']:
        for c in ['SOD', 'FLOE', 'JOINT']:
            for g in ['all', 'pairing_unrecoverable', 'pairing_recoverable']:
                num = den = 0.0
                for k in (keys if keys is not None else per_scene):
                    v = per_scene[k]
                    if (svc == 'ALL' or v['service'] == svc) and c in v:
                        num += v[c][g][0]; den += v[c][g][1]
                out.setdefault(svc, {}).setdefault(c, {})[g] = num / den if den else None
    return out


def print_result(r):
    print(f'\n=== variant {r["variant"]}: official scores ===')
    for s, o in r['official'].items():
        print(f"{s:4s}  SIC R2 {o['SIC_R2']:.1f}   SOD F1 {o['SOD_F1']:.1f}   FLOE F1 {o['FLOE_F1']:.1f}   "
              f"combined {o['combined']:.1f}   FLOE per class {o['FLOE_F1_per_class']}")
    print('=== official scores, ice-conditional decision (water only where predicted SIC = 0) ===')
    for s, o in r.get('official_icecond', {}).items():
        print(f"{s:4s}  SIC R2 {o['SIC_R2']:.1f}   SOD F1 {o['SOD_F1']:.1f}   FLOE F1 {o['FLOE_F1']:.1f}   "
              f"combined {o['combined']:.1f}   FLOE per class {o['FLOE_F1_per_class']}")
    print('=== polygon ice-composition L1 error (0-2, lower is better; ice-weighted) ===')
    for s, cs in r['composition_L1'].items():
        for c, g in cs.items():
            print(f'{s:4s} {c:5s} ' + '   '.join(f'{k} {v:.3f}' if v is not None else f'{k} -' for k, v in g.items()))
    print('=== share of ice per class, ALL (egg code vs predicted) ===')
    for c in ['SOD', 'FLOE']:
        for cls, v in r['composition'].get('ALL', {}).get(c, {}).items():
            print(f"  {c:4s} {cls:10s} egg {v['egg_%']:5.1f}%   pred {v['pred_%']:5.1f}%")

# compare
def run_compare(a):
    res = {}
    for item in a.results:
        name, path = item.split('=', 1)
        res[name] = json.load(open(path))
    names = list(res)
    print('official (ALL)      ' + ''.join(f'{n:>9s}' for n in names))
    for m in ['SIC_R2', 'SOD_F1', 'FLOE_F1', 'combined']:
        print(f'  {m:18s}' + ''.join(f'{res[n]["official"]["ALL"][m]:9.1f}' for n in names))
    if all('official_icecond' in res[n] for n in names):
        print('official, ice-conditional decision (ALL)')
        for m in ['SIC_R2', 'SOD_F1', 'FLOE_F1', 'combined']:
            print(f'  {m:18s}' + ''.join(f'{res[n]["official_icecond"]["ALL"][m]:9.1f}' for n in names))
    print('composition L1 (ALL, lower is better)')
    for c in ['SOD', 'FLOE', 'JOINT']:
        for g in ['all', 'pairing_unrecoverable', 'pairing_recoverable']:
            vals = [res[n]['composition_L1']['ALL'][c][g] for n in names]
            print(f'  {c:5s} {g:22s}' + ''.join(f'{v:9.3f}' if v is not None else '        -' for v in vals))
    x, y = a.pair if a.pair else names[-2:]
    keys = sorted(set(res[x]['per_scene']) & set(res[y]['per_scene']))
    rng = np.random.default_rng(0)
    print(f'\npaired bootstrap over {len(keys)} test scenes ({a.boot} resamples): {y} minus {x} '
          f'(negative = {y} better)')
    for c, g in [('JOINT', 'pairing_unrecoverable'), ('JOINT', 'all'), ('FLOE', 'all'), ('SOD', 'all')]:
        def l1(name, ks):
            num = sum(res[name]['per_scene'][k][c][g][0] for k in ks if c in res[name]['per_scene'][k])
            den = sum(res[name]['per_scene'][k][c][g][1] for k in ks if c in res[name]['per_scene'][k])
            return num / den if den else np.nan
        obs = l1(y, keys) - l1(x, keys)
        diffs = []
        for _ in range(a.boot):
            ks = [keys[i] for i in rng.integers(len(keys), size=len(keys))]
            diffs.append(l1(y, ks) - l1(x, ks))
        lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
        frac = float(np.mean(np.array(diffs) < 0))
        print(f'  {c:5s} {g:22s} diff {obs:+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]   P({y} better) {frac:.2f}')

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    c = sub.add_parser('cache')
    c.add_argument('--mmseaice', required=True); c.add_argument('--checkpoint', required=True)
    c.add_argument('--rtt-train', required=True); c.add_argument('--targets', required=True, help='eggcode_targets/scenes')
    c.add_argument('--out', required=True); c.add_argument('--workers', type=int, default=16)
    c.add_argument('--limit', type=int)

    t = sub.add_parser('train')
    t.add_argument('--variant', choices=['B', 'C', 'D', 'F'], required=True)
    t.add_argument('--cache', required=True); t.add_argument('--mmseaice', required=True)
    t.add_argument('--checkpoint', required=True); t.add_argument('--out', required=True)
    t.add_argument('--iters', type=int, default=15000); t.add_argument('--batch', type=int, default=16)
    t.add_argument('--patch', type=int, default=256); t.add_argument('--lr', type=float, default=1e-4)
    t.add_argument('--warmup', type=int, default=300)
    t.add_argument('--w-sic', type=float, default=1.0); t.add_argument('--w-marg', type=float, default=3.0)
    t.add_argument('--w-joint', type=float, default=3.0)
    t.add_argument('--max-unknown', type=float, default=0.2)
    t.add_argument('--w-emd', type=float, default=0.0, help='ablation: weight of the ordinal floe penalty (squared EMD)')
    t.add_argument('--service', choices=['ALL', 'CIS', 'DMI'], default='ALL', help='ablation: train on one ice service')
    t.add_argument('--w-ot', type=float, default=3.0, help='D: weight of the OT pseudo-label cross-entropy')
    t.add_argument('--ot-eps', type=float, default=0.5, help='D: Sinkhorn entropy (smaller = sharper pseudo-labels)')
    t.add_argument('--ot-iters', type=int, default=5, help='D: Sinkhorn iterations')
    t.add_argument('--ot-hard', action='store_true', help='D: hard (argmax) pseudo-labels instead of soft')
    t.add_argument('--val-frac', type=float, default=0.05); t.add_argument('--val-patches', type=int, default=128)
    t.add_argument('--eval-every', type=int, default=1000); t.add_argument('--log-every', type=int, default=50)
    t.add_argument('--workers', type=int, default=8); t.add_argument('--seed', type=int, default=0)
    t.add_argument('--device', default=dev)

    e = sub.add_parser('eval')
    e.add_argument('--variant', choices=['A', 'B', 'C', 'D', 'F'], required=True)
    e.add_argument('--model', help='trained best.pt (omit for A)')
    e.add_argument('--mmseaice', required=True); e.add_argument('--checkpoint', required=True)
    e.add_argument('--rtt-test', required=True); e.add_argument('--targets', required=True)
    e.add_argument('--out', required=True); e.add_argument('--max-unknown', type=float, default=0.2)
    e.add_argument('--save-dir', help='also save per-polygon results and low-res output maps here')
    e.add_argument('--device', default=dev)

    m = sub.add_parser('compare')
    m.add_argument('results', nargs='+', help='NAME=eval.json')
    m.add_argument('--pair', nargs=2, help='the two names to bootstrap (default: last two)')
    m.add_argument('--boot', type=int, default=2000)

    a = ap.parse_args()
    {'cache': run_cache, 'train': run_train, 'eval': run_eval, 'compare': run_compare}[a.cmd](a)


if __name__ == '__main__':
    main()
