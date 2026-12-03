#!/usr/bin/env python
"""Find where all models agree with each other but not with the ice chart."""
import os, re, glob, argparse, datetime
import numpy as np
import xarray as xr
import torch
import torch.nn.functional as F

NAMES = {'SOD': ['water', 'new', 'young', 'thin FYI', 'thick FYI', 'old'],
         'FLOE': ['water', 'cake', 'small', 'medium', 'big', 'vast', 'bergs']}


def ts(s, fmt):
    return datetime.datetime.strptime(s, fmt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rtt-test', required=True)
    ap.add_argument('--raw-test', required=True)
    ap.add_argument('--dir', action='append', required=True, help='NAME=eval save dir (with maps/)')
    ap.add_argument('--chart', default='SOD', choices=['SOD', 'FLOE'])
    ap.add_argument('--top', type=int, default=6, help='show the N scenes with the most disputed ice')
    a = ap.parse_args()
    dirs = dict(s.split('=', 1) for s in a.dir)
    field, egg_key, use_key = (('sod_cls', 'egg_sod', 'use_sod') if a.chart == 'SOD' else ('floe_cls', 'egg_floe', 'use_floe'))
    names = NAMES[a.chart]

    raw = {}
    for p in glob.glob(os.path.join(a.raw_test, '*.nc')):
        b = os.path.basename(p)
        k = re.search(r'(\d{8}T\d{6})', b).group(1) + '_' + re.search(r'icechart_(cis|dmi)', b).group(1)
        raw[k] = b

    rows = []
    first = list(dirs.values())[0]
    for mp in sorted(glob.glob(os.path.join(first, 'maps', '*.npz'))):
        key = os.path.basename(mp)[:-4]
        ms = [np.load(os.path.join(d, 'maps', key + '.npz')) for d in dirs.values()]
        m0 = ms[0]
        poly, ct = m0['poly'], m0['ct']
        valid = poly >= 0
        pid = np.maximum(poly, 0)
        egg = m0[egg_key]
        comp = egg[:, 1:] / np.maximum(egg[:, 1:].sum(1, keepdims=True), 1e-6)
        egg_dom = np.where(ct > 0, comp.argmax(1) + 1, 0)[pid]
        ice = valid & m0[use_key][pid] & (ct[pid] > 0)
        preds = np.stack([m[field] for m in ms])
        agree = (preds == preds[0]).all(0)
        disputed = ice & agree & (preds[0] != egg_dom)
        icepx = float((ct[pid] * ice).sum())
        share = float((ct[pid] * disputed).sum() / icepx) if icepx else np.nan

        rtt = os.path.join(a.rtt_test, key + '_prep.nc')
        with xr.open_dataset(rtt, engine='h5netcdf') as ds:
            la = torch.from_numpy(ds['sar_grid2d_latitude'].values.astype(np.float32))[None, None]
            lo = torch.from_numpy(ds['sar_grid2d_longitude'].values.astype(np.float32))[None, None]
        lat = F.interpolate(la, size=poly.shape, mode='bilinear', align_corners=True)[0, 0].numpy()
        lon = F.interpolate(lo, size=poly.shape, mode='bilinear', align_corners=True)[0, 0].numpy()

        sar_t = ts(key[:15], '%Y%m%dT%H%M%S')
        chart_t, gap = None, None
        if key in raw:
            mt = re.search(r'icechart_(?:cis|dmi)_\w*?_(\d{8}T\d{4})Z', raw[key])
            md = re.search(r'icechart_dmi_(\d{12})', raw[key])
            if mt:
                chart_t = ts(mt.group(1), '%Y%m%dT%H%M')
            elif md:
                chart_t = ts(md.group(1), '%Y%m%d%H%M')
            if chart_t:
                gap = (sar_t - chart_t).total_seconds() / 3600
        pair = ''
        box = None
        if disputed.any():
            pr, eg = preds[0][disputed], egg_dom[disputed]
            codes, n = np.unique(pr * 10 + eg, return_counts=True)
            top = codes[np.argsort(n)[::-1][:2]]
            pair = '; '.join(f'models {names[c // 10]} / chart {names[c % 10]} ({100 * n[codes == c][0] / n.sum():.0f}%)' for c in top)
            dl, dn = lat[disputed], lon[disputed]
            box = (np.percentile(dn, 5), np.percentile(dl, 5), np.percentile(dn, 95), np.percentile(dl, 95))
        rows.append(dict(key=key, share=share, sar_t=sar_t, chart_t=chart_t, gap=gap, pair=pair, box=box,
                         center=(float(np.nanmean(lat)), float(np.nanmean(lon)))))

    rows.sort(key=lambda r: -np.nan_to_num(r['share']))
    print(f'{a.chart}: share of ice where all of {list(dirs)} agree with each other but not with the chart\n')
    for r in rows:
        print(f"{r['key']}  disputed {100 * np.nan_to_num(r['share']):5.1f}% of ice   SAR {r['sar_t']:%Y-%m-%d %H:%M}  "
              f"chart {r['chart_t']:%Y-%m-%d %H:%M}  gap {r['gap']:+.1f} h" if r['chart_t'] else
              f"{r['key']}  disputed {100 * np.nan_to_num(r['share']):5.1f}% of ice   SAR {r['sar_t']:%Y-%m-%d %H:%M}")
    print('\n--- details for the most disputed scenes ---')
    for r in rows[:a.top]:
        print(f"\n{r['key']}  ({100 * np.nan_to_num(r['share']):.1f}% of ice disputed)")
        print(f"  scene centre lat {r['center'][0]:.2f}, lon {r['center'][1]:.2f}")
        if r['box']:
            x0, y0, x1, y1 = r['box']
            print(f"  disputed area: lat {y0:.2f} to {y1:.2f}, lon {x0:.2f} to {x1:.2f}")
            print(f"  most common: {r['pair']}")
            pad = 1.0
            print(f"  Worldview (MODIS true colour, {r['sar_t']:%Y-%m-%d}): https://worldview.earthdata.nasa.gov/?p=geographic"
                  f"&l=MODIS_Terra_CorrectedReflectance_TrueColor,MODIS_Aqua_CorrectedReflectance_TrueColor,Coastlines_15m"
                  f"&t={r['sar_t']:%Y-%m-%d}&v={x0 - pad:.2f},{y0 - pad / 2:.2f},{x1 + pad:.2f},{y1 + pad / 2:.2f}")
        month = r['sar_t'].month
        if month in (11, 12, 1, 2):
            print('  note: polar night likely -> no optical imagery for this date')


if __name__ == '__main__':
    main()
