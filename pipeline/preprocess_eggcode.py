#!/usr/bin/env python
"""Build egg-code training targets from the AI4Arctic raw scenes."""
import os, re, glob, time, argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd
import xarray as xr

# code tables
CONC_FRAC = {0: 0.0, **{c: c / 100 for c in range(10, 91, 10)}, 91: 0.95, 92: 1.0, 1: 0.05, 2: 0.05}
SIC_TENTHS = {0: 0, 1: 0, 2: 0, **{c: c // 10 for c in range(10, 91, 10)}, 91: 10, 92: 10}
SOD_CLASS = {81: 1, 82: 1, 83: 2, 84: 2, 85: 2, 87: 3, 88: 3, 89: 3, 86: 4, 91: 4, 93: 4, 95: 5, 96: 5, 97: 5}
FLOE_CLASS = {22: 1, 1: 1, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 5, 9: 6, 10: 6}
DOM = 0.65
MASK = 255


def scene_key(name):
    """Scene key <start time>_<service>, shared by the raw and RTT datasets."""
    name = os.path.basename(name)
    start = re.search(r'(\d{8}T\d{6})', name).group(1)
    svc = re.search(r'(?:icechart_)?(cis|dmi)', name).group(1)
    return f'{start}_{svc}'

# reading
def read_codes(ds):
    rows = [r.decode() if isinstance(r, bytes) else str(r) for r in np.atleast_1d(ds['polygon_codes'].values)]
    header = [h.strip() for h in rows[0].split(';')]
    df = pd.DataFrame([[x.strip() for x in r.split(';')] for r in rows[1:] if r.strip()], columns=header)
    for c in header:
        if c.upper() != 'POLY_TYPE':
            df[c] = pd.to_numeric(df[c], errors='coerce')
    return df.rename(columns={header[0]: 'poly_id'})


def polygon_table(codes):
    """Per-polygon targets from the egg codes. Rows with unknown CT or land are dropped."""
    c = codes.copy()
    ptype = c['POLY_TYPE'].astype(str).str.upper() if 'POLY_TYPE' in c else pd.Series('', index=c.index)
    ct_code = c['CT'].where(~ptype.eq('W'), 0)
    ct = ct_code.map(CONC_FRAC)
    keep = ct.notna() & ~ptype.eq('L')
    c, ct, ct_code = c[keep].reset_index(drop=True), ct[keep].to_numpy(np.float32), ct_code[keep].to_numpy()

    single = (c['CA'].isna() | (c['CA'] == -9)) & (c['CT'] > 0) & (c['CT'] != 99) & (c['SA'] > 0)
    c.loc[single, 'CA'] = c.loc[single, 'CT']

    P = len(c)
    joint = np.zeros((P, 6, 7), np.float32)
    rows = np.arange(P)
    for k in 'ABC':
        conc = c[f'C{k}'].where(c[f'C{k}'] != 99).map(CONC_FRAC).fillna(0).to_numpy(np.float32)
        s = c[f'S{k}'].map(SOD_CLASS).fillna(0).to_numpy(int)
        f = c[f'F{k}'].map(FLOE_CLASS).fillna(0).to_numpy(int)
        np.add.at(joint, (rows, s, f), conc)

    ice = joint.sum((1, 2))
    known = joint[:, 1:, 1:] > 0
    pairing = (known.any(2).sum(1) >= 2) & (known.any(1).sum(1) >= 2)
    floe_known = (ice > 0) & (joint[:, :, 0].sum(1) < 1e-6)

    def dominant(per_class):
        with np.errstate(invalid='ignore', divide='ignore'):
            share = per_class.max(1) / ice
        lab = np.where(share >= DOM, per_class.argmax(1) + 1, MASK)
        return np.where(ct == 0, 0, lab).astype(np.uint8)

    return dict(poly_ids=c['poly_id'].to_numpy(np.int64), ct=ct, joint=joint,
                floe_known=floe_known, pairing_unrec=pairing,
                sic=np.array([SIC_TENTHS.get(int(x), MASK) for x in ct_code], np.uint8),
                sod=dominant(joint[:, 1:, :].sum(2)), floe=dominant(joint[:, :, 1:].sum(1)))


def index_map(raw, poly_ids, fill):
    """Polygon-id image -> table-row image (-1 where the id is not in the table or is fill)."""
    order = np.argsort(poly_ids)
    sorted_ids = poly_ids[order]
    a = raw.astype(np.int64)
    pos = np.clip(np.searchsorted(sorted_ids, a), 0, len(sorted_ids) - 1)
    hit = (sorted_ids[pos] == a) & (a >= 0)
    if fill is not None:
        hit &= raw != fill
    dtype = np.int16 if len(poly_ids) < 32767 else np.int32
    return np.where(hit, order[pos], -1).astype(dtype)


def fit_to(img, shape):
    """Crop or pad (-1) img to shape (the raw/2 grid can differ from RTT by a pixel)."""
    out = np.full(shape, -1, img.dtype)
    h, w = min(shape[0], img.shape[0]), min(shape[1], img.shape[1])
    out[:h, :w] = img[:h, :w]
    return out

# one scene
def process_scene(job):
    path, out_dir, rtt_path, factor = job
    name = os.path.basename(path)
    key = scene_key(name)
    row = dict(scene=name, key=key, service=re.search(r'icechart_(cis|dmi)', name).group(1).upper())
    try:
        with xr.open_dataset(path, mask_and_scale=False) as ds:
            codes = read_codes(ds)
            da = ds['polygon_icechart']
            fill = da.attrs.get('_FillValue', da.encoding.get('_FillValue'))
            raw = da.values
        t = polygon_table(codes)
        row.update(raw_h=raw.shape[0], raw_w=raw.shape[1], n_polys=len(t['ct']))

        # 40 m -> 80 m: try both offsets, keep the one matching the RTT SIC chart
        offsets = [0] if not rtt_path or factor == 1 else list(range(factor))
        best = None
        rtt_sic = None
        if rtt_path and rtt_path.endswith('.npz'):
            rtt_sic = np.load(rtt_path)['SIC']
            row.update(rtt_h=rtt_sic.shape[0], rtt_w=rtt_sic.shape[1])
        elif rtt_path:
            with xr.open_dataset(rtt_path, mask_and_scale=False) as r:
                has_sic = 'SIC' in r
                if has_sic:
                    rtt_sic = r['SIC'].values
            if not has_sic:
                with xr.open_dataset(rtt_path.replace('_prep.nc', '_prep_reference.nc'), mask_and_scale=False) as r:
                    rtt_sic = r['SIC'].values
            row.update(rtt_h=rtt_sic.shape[0], rtt_w=rtt_sic.shape[1])
        for off in offsets:
            poly = index_map(raw[off::factor, off::factor], t['poly_ids'], fill)
            if rtt_sic is None:
                best = (None, off, poly); break
            poly = fit_to(poly, rtt_sic.shape)
            ours = np.where(poly >= 0, t['sic'][np.maximum(poly, 0)], MASK)
            both = (ours != MASK) & (rtt_sic != MASK)
            agree = float((ours[both] == rtt_sic[both]).mean()) if both.any() else np.nan
            if best is None or (agree > best[0]):
                best = (agree, off, poly)
        agree, off, poly = best
        row.update(offset=off, sic_agree=agree, h=poly.shape[0], w=poly.shape[1],
                   ignore_frac=float((poly < 0).mean()))

        np.savez_compressed(os.path.join(out_dir, 'scenes', key + '.npz'), poly=poly, factor=factor,
                            offset=off, scene=name, **t)
        row['status'] = 'ok'
    except Exception as e:
        row['status'] = f'FAIL {e!r}'
    return row

# main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='folder with the raw .nc scenes (searched recursively)')
    ap.add_argument('--out', required=True, help='output folder')
    ap.add_argument('--rtt', help='folder with the ready-to-train .nc files, or the SIC-only .npz files from '
                                  'export_rtt_sic.py (enables the grid check)')
    ap.add_argument('--factor', type=int, default=2, help='raw 40 m pixels per output pixel (2 = RTT 80 m grid)')
    ap.add_argument('--limit', type=int, help='first N scenes only (testing)')
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, 'scenes'), exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.data, '**', '*.nc'), recursive=True))
    if args.limit:
        files = files[:args.limit]
    rtt = {}
    if args.rtt:
        cands = [p for ext in ('*.nc', '*.npz') for p in glob.glob(os.path.join(args.rtt, '**', ext), recursive=True)]
        rtt = {scene_key(p): p for p in cands if '_reference' not in os.path.basename(p)}
        print(f'{len(rtt)} ready-to-train files found', flush=True)

    jobs = [(f, args.out, rtt.get(scene_key(f)), args.factor) for f in files]
    n_workers = int(os.environ.get('SLURM_CPUS_PER_TASK', 1))
    print(f'{len(jobs)} raw scenes, {sum(j[2] is not None for j in jobs)} with an RTT match, '
          f'{n_workers} workers', flush=True)

    rows, t0 = [], time.time()
    with Pool(n_workers) as pool:
        for i, row in enumerate(pool.imap_unordered(process_scene, jobs), 1):
            rows.append(row)
            if row['status'] != 'ok':
                print('[FAIL]', row['scene'], row['status'], flush=True)
            if i % 25 == 0 or i == len(jobs):
                print(f'  {i}/{len(jobs)} scenes, {(time.time() - t0) / 60:.1f} min', flush=True)

    idx = pd.DataFrame(rows).sort_values('scene')
    idx.to_csv(os.path.join(args.out, 'scene_index.csv'), index=False)
    ok = idx[idx.status == 'ok']
    print(f'\n{len(ok)}/{len(idx)} scenes ok:', ok.groupby('service').size().to_dict())
    if 'sic_agree' in ok and ok['sic_agree'].notna().any():
        print('SIC agreement with RTT (fraction of pixels):')
        print(ok.groupby('service')['sic_agree'].describe().round(3).to_string())
        print('offset chosen:', ok['offset'].value_counts().to_dict())
        low = ok[ok['sic_agree'] < 0.95]
        if len(low):
            print(f'{len(low)} scenes below 0.95 agreement: check them in scene_index.csv')


if __name__ == '__main__':
    main()
