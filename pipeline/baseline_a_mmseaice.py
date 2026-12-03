#!/usr/bin/env python
"""Baseline A: pretrained MMSeaIce on the 20 test scenes."""
import os, re, sys, glob, json, types, pickle, argparse, datetime, collections

import numpy as np
import xarray as xr
import torch
import torch.nn.functional as F

N_CLASSES = {'SIC': 12, 'SOD': 7, 'FLOE': 8}
MASK = 255
FLOE_NAMES = {1: 'cake', 2: 'small', 3: 'medium', 4: 'big', 5: 'vast', 6: 'bergs'}
SOD_NAMES = {1: 'new', 2: 'young', 3: 'thin FYI', 4: 'thick FYI', 5: 'old'}

# loading the checkpoint without mmcv
class _Loose(dict):
    """Stand-in for mmcv classes when unpickling the checkpoint."""
    def __init__(self, *a, **k): super().__init__()
    def __setstate__(self, state):
        if isinstance(state, dict): self.update({k: v for k, v in state.items() if v is not state})
    def __call__(self, *a, **k): return _Loose()


class _Unpickler(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod.startswith(('mmcv', 'addict', '__main__', 'functions')):
            return type(name, (_Loose,), {})
        return super().find_class(mod, name)


_pickle_mod = types.ModuleType('ckpt_pickle')
_pickle_mod.Unpickler = _Unpickler
_pickle_mod.load = pickle.load
_pickle_mod.__name__ = 'ckpt_pickle'


def plain(x):
    """ConfigDict stand-ins -> plain dicts (recursively)."""
    if isinstance(x, dict): return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return type(x)(plain(v) for v in x)
    return x


def load_checkpoint(path):
    try:
        ck = torch.load(path, map_location='cpu', pickle_module=_pickle_mod, weights_only=False)
    except TypeError:
        ck = torch.load(path, map_location='cpu', pickle_module=_pickle_mod)
    return ck['model_state_dict'], plain(ck['train_options']), ck.get('epoch')

# input preparation
def variable_groups(opts):
    v = opts['train_variables']
    sar = [x for x in v if 'sar' in x or 'map' in x]
    amsrenv = [x for x in v if 'sar' not in x and 'map' not in x and 'aux' not in x]
    aux = [x for x in v if 'aux' in x]
    return sar, amsrenv, aux


def norm_month(scene_id):
    """MMSeaIce get_norm_month: month index 0-11 mapped to [-1, 1]."""
    date = datetime.datetime.strptime(re.search(r'\d{8}T\d{6}', scene_id).group(0), '%Y%m%dT%H%M%S')
    return 2 * (date.month - 1) / 11 - 1


def prep_inputs(scene, opts):
    sar, amsrenv, aux = variable_groups(opts)
    up = opts.get('loader_upsampling', 'nearest')
    size = scene['nersc_sar_primary'].values.shape
    feats = [torch.from_numpy(scene[sar].to_array().values).unsqueeze(0)]
    if amsrenv:
        feats.append(F.interpolate(torch.from_numpy(scene[amsrenv].to_array().values).unsqueeze(0), size=size, mode=up))
    if 'aux_time' in aux:
        feats.append(torch.from_numpy(np.full(size, norm_month(scene.attrs['scene_id']))).view(1, 1, *size))
    for var, key, grid in [('aux_lat', 'latitude', 'sar_grid2d_latitude'), ('aux_long', 'longitude', 'sar_grid2d_longitude')]:
        if var in aux:
            a = (scene[grid].values - opts[key]['mean']) / opts[key]['std']
            feats.append(F.interpolate(torch.from_numpy(a).view(1, 1, *a.shape), size=size, mode=up))
    x = torch.cat(feats, axis=1)
    if opts['down_sample_scale'] != 1:
        x = F.interpolate(x, scale_factor=1 / opts['down_sample_scale'], mode=opts.get('loader_downsampling', 'nearest'))
    return x.float(), size


def prep_reference(ref, opts, size):
    """Reference charts as MMSeaIce's test() evaluates them: downsampled (nearest), then back up."""
    y = torch.from_numpy(ref[['SIC', 'SOD', 'FLOE']].to_array().values.astype(np.float32)).unsqueeze(0)
    y = F.interpolate(y, scale_factor=1 / opts['down_sample_scale'], mode='nearest')
    y = F.interpolate(y, size=size, mode='nearest')[0]
    return {c: y[i].numpy().astype(np.uint8) for i, c in enumerate(['SIC', 'SOD', 'FLOE'])}

# metrics accumulated scene by scene
class Scores:
    def __init__(self):
        self.cm = {c: np.zeros((N_CLASSES[c], N_CLASSES[c]), np.int64) for c in ['SOD', 'FLOE']}
        self.r2 = np.zeros(5)

    def add(self, true, pred):
        for c in ['SOD', 'FLOE']:
            m = true[c] != MASK
            self.cm[c] += np.bincount(true[c][m].astype(np.int64) * N_CLASSES[c] + pred[c][m].astype(np.int64),
                                      minlength=N_CLASSES[c] ** 2).reshape(N_CLASSES[c], N_CLASSES[c])
        m = true['SIC'] != MASK
        t, p = true['SIC'][m].astype(np.float64), pred['SIC'][m].astype(np.float64)
        self.r2 += [len(t), t.sum(), (t ** 2).sum(), ((t - p) ** 2).sum(), 0]

    def result(self):
        out = {}
        n, s, s2, sse, _ = self.r2
        out['SIC_R2'] = 100 * (1 - sse / (s2 - s ** 2 / n))
        for c in ['SOD', 'FLOE']:
            cm = self.cm[c]; tp = np.diag(cm); support = cm.sum(1)
            with np.errstate(invalid='ignore', divide='ignore'):
                prec, rec = tp / cm.sum(0), tp / support
                f1 = np.nan_to_num(2 * prec * rec / (prec + rec))
            out[f'{c}_F1'] = 100 * (f1 * support).sum() / support.sum()
            out[f'{c}_F1_per_class'] = {int(k): round(100 * f1[k], 2) for k in range(len(f1)) if support[k] > 0}
            out[f'{c}_confusion'] = cm.tolist()
        out['combined'] = (2 * out['SIC_R2'] + 2 * out['SOD_F1'] + out['FLOE_F1']) / 5
        return out

# egg-code evaluation
def eggcode_eval(pred_full, t, service):
    """pred_full: SOD/FLOE class maps at 80 m; t: preprocess_eggcode npz (poly map on the same grid)."""
    poly = t['poly']
    h, w = min(poly.shape[0], pred_full['SOD'].shape[0]), min(poly.shape[1], pred_full['SOD'].shape[1])
    poly = poly[:h, :w].astype(np.int64)
    valid = poly >= 0
    P = len(t['ct'])
    px = np.bincount(poly[valid], minlength=P).astype(np.float64)
    joint, ct = t['joint'], t['ct']
    rows = []
    for chart, n_cls, egg in [('FLOE', 6, joint[:, :, 1:].sum(1)), ('SOD', 5, joint[:, 1:, :].sum(2))]:
        pr = pred_full[chart][:h, :w][valid].astype(np.int64)
        counts = np.zeros((P, n_cls + 1))
        np.add.at(counts, (poly[valid], np.minimum(pr, n_cls)), 1)
        pred_ice_frac = counts[:, 1:] / np.maximum(px, 1)[:, None]
        for i in range(P):
            if px[i] == 0 or ct[i] <= 0: continue
            e, p = egg[i], pred_ice_frac[i]
            e_n = e / e.sum() if e.sum() > 0 else None
            p_n = p / p.sum() if p.sum() > 0 else np.zeros_like(p)
            rows.append(dict(service=service, chart=chart, poly=i, pixels=px[i], ct=float(ct[i]),
                             ice_px=px[i] * ct[i], pairing_unrec=bool(t['pairing_unrec'][i]),
                             floe_known=bool(t['floe_known'][i]),
                             egg_ice_px=(e * px[i]).tolist(), pred_ice_px=(p * px[i]).tolist(),
                             l1=float(np.abs(e_n - p_n).sum()) if e_n is not None else np.nan))
    return rows


def summarise_egg(rows):
    import pandas as pd
    d = pd.DataFrame(rows)
    out = {}
    for chart, names in [('FLOE', FLOE_NAMES), ('SOD', SOD_NAMES)]:
        g = d[d.chart == chart]
        if chart == 'FLOE':
            g = g[g.floe_known]
        for svc, gs in list(g.groupby('service')) + [('ALL', g)]:
            egg = np.sum(np.stack(gs.egg_ice_px.values), 0)
            pred = np.sum(np.stack(gs.pred_ice_px.values), 0)
            comp = {names[k + 1]: {'egg_code_%': round(100 * egg[k] / egg.sum(), 1),
                                   'predicted_%': round(100 * pred[k] / pred.sum(), 1)} for k in range(len(egg))}
            ok = gs.l1.notna()
            w = gs.ice_px[ok]
            l1 = {'all': float(np.average(gs.l1[ok], weights=w)) if w.sum() else None}
            for flag, name in [(True, 'pairing_unrecoverable'), (False, 'pairing_recoverable')]:
                m = ok & (gs.pairing_unrec == flag)
                l1[name] = float(np.average(gs.l1[m], weights=gs.ice_px[m])) if gs.ice_px[m].sum() else None
            out[f'{chart}_{svc}'] = {'ice_composition': comp, 'L1_composition_error (0-2, ice-weighted)': l1,
                                     'polygons': int(len(gs))}
    return out

# main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mmseaice', required=True, help='MMSeaIce repository folder (for unet.py)')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--rtt-test', required=True, help='folder with *_prep.nc and *_prep_reference.nc test files')
    ap.add_argument('--targets', help='preprocess_eggcode.py output for the RAW test scenes (its scenes/ folder)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, 'predictions'), exist_ok=True)

    state, opts, epoch = load_checkpoint(args.checkpoint)
    print(f"checkpoint epoch {epoch}; model {opts['model_selection']}, filters {opts['unet_conv_filters']}, "
          f"downsample x{opts['down_sample_scale']}, {len(opts['train_variables'])} input variables", flush=True)
    for k, v in dict(n_classes=N_CLASSES, conv_kernel_size=(3, 3), conv_stride_rate=(1, 1),
                     conv_dilation_rate=(1, 1), conv_padding=(1, 1), conv_padding_style='zeros').items():
        opts.setdefault(k, v)

    sys.path.insert(0, args.mmseaice)
    from unet import UNet_regression
    net = UNet_regression(opts)
    net.load_state_dict(state)
    net.to(args.device).eval()
    print('model loaded on', args.device, flush=True)

    files = sorted(f for f in glob.glob(os.path.join(args.rtt_test, '*_prep.nc')))
    print(len(files), 'test scenes', flush=True)
    scores = {'ALL': Scores(), 'CIS': Scores(), 'DMI': Scores()}
    egg_rows = []
    for f in files:
        name = os.path.basename(f)
        key = name.replace('_prep.nc', '')
        svc = 'CIS' if '_cis' in key else 'DMI'
        with xr.open_dataset(f, engine='h5netcdf') as scene, \
             xr.open_dataset(f.replace('_prep.nc', '_prep_reference.nc'), engine='h5netcdf') as ref:
            x, size = prep_inputs(scene, opts)
            true = prep_reference(ref, opts, size)
        with torch.no_grad():
            out = net(x.to(args.device))
        sic = out['SIC'].permute(0, 3, 1, 2)
        sod_p, floe_p = torch.softmax(out['SOD'], 1), torch.softmax(out['FLOE'], 1)
        np.savez_compressed(os.path.join(args.out, 'predictions', key + '.npz'),
                            sic=sic[0, 0].cpu().numpy().astype(np.float16),
                            sod_prob=sod_p[0].cpu().numpy().astype(np.float16),
                            floe_prob=floe_p[0].cpu().numpy().astype(np.float16))
        # upsample to 80 m (nearest) before deciding classes, as MMSeaIce does
        pred = {'SIC': torch.clamp(torch.round(F.interpolate(sic, size=size, mode='nearest')), 0, N_CLASSES['SIC'])[0, 0],
                'SOD': torch.argmax(F.interpolate(out['SOD'], size=size, mode='nearest'), 1)[0],
                'FLOE': torch.argmax(F.interpolate(out['FLOE'], size=size, mode='nearest'), 1)[0]}
        pred = {c: v.cpu().numpy().astype(np.uint8) for c, v in pred.items()}
        for s in ('ALL', svc):
            scores[s].add(true, pred)
        msg = ''
        if args.targets:
            tf = os.path.join(args.targets, key + '.npz')
            if os.path.exists(tf):
                egg_rows += eggcode_eval(pred, np.load(tf), svc)
            else:
                msg = '  (no egg-code targets found)'
        print(f'  {key}{msg}', flush=True)

    result = {s: sc.result() for s, sc in scores.items() if sc.r2[0] > 0}
    if egg_rows:
        result['eggcode'] = summarise_egg(egg_rows)
    with open(os.path.join(args.out, 'baseline_a_results.json'), 'w') as fh:
        json.dump(result, fh, indent=1)

    print('\n=== Official AutoICE-style scores (published MMSeaIce: SIC 91.7, SOD 87.2, FLOE 73.7) ===')
    for s, r in result.items():
        if s == 'eggcode': continue
        print(f"{s:4s}  SIC R2 {r['SIC_R2']:.1f}   SOD F1 {r['SOD_F1']:.1f}   FLOE F1 {r['FLOE_F1']:.1f}   "
              f"combined {r['combined']:.1f}")
        print(f"      FLOE F1 per class (0=water,1=cake..6=bergs): {r['FLOE_F1_per_class']}")
    if 'eggcode' in result:
        print('\n=== Against the egg codes: share of ice per class (egg code vs predicted) ===')
        for k, v in result['eggcode'].items():
            print(f'{k} ({v["polygons"]} polygons):')
            for cls, d in v['ice_composition'].items():
                print(f"   {cls:10s} egg {d['egg_code_%']:5.1f}%   predicted {d['predicted_%']:5.1f}%")
            print('   L1 composition error:', {a: (round(b, 3) if b is not None else None)
                                               for a, b in v['L1_composition_error (0-2, ice-weighted)'].items()})
    print('\nsaved', os.path.join(args.out, 'baseline_a_results.json'))


if __name__ == '__main__':
    main()
