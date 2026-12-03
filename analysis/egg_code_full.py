#!/usr/bin/env python
"""H1/H2 egg-code analysis on the AI4Arctic raw dataset."""
import os, re, glob, time, argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# code tables
CONC_FRAC = {**{c: c / 100 for c in range(10, 91, 10)}, 91: 0.95, 92: 1.0, 1: 0.05, 2: 0.05}
SOD_CLASS = {81: 1, 82: 1, 83: 2, 84: 2, 85: 2, 87: 3, 88: 3, 89: 3, 86: 4, 91: 4, 93: 4, 95: 5, 96: 5, 97: 5}
SOD_NAMES = {1: 'new', 2: 'young', 3: 'thin FYI', 4: 'thick FYI', 5: 'old'}
FLOE_CLASS = {22: 1, 1: 1, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 5, 9: 6, 10: 6}
FLOE_NAMES = {1: 'cake', 2: 'small', 3: 'medium', 4: 'big', 5: 'vast', 6: 'bergs'}
FLOE_FIG = {**FLOE_NAMES, 7: 'fast ice', 8: 'strips/level', 9: 'missing (99/-9)'}
DOM = 0.65

# reading one scene
def read_codes(ds):
    """polygon_codes is a list of 'id;CT;CA;SA;FA;...' strings. First row = header."""
    rows = [r.decode() if isinstance(r, bytes) else str(r) for r in np.atleast_1d(ds['polygon_codes'].values)]
    header = [h.strip() for h in rows[0].split(';')]
    df = pd.DataFrame([[x.strip() for x in r.split(';')] for r in rows[1:] if r.strip()], columns=header)
    for c in header:
        if c.upper() != 'POLY_TYPE':
            df[c] = pd.to_numeric(df[c], errors='coerce')
    return df.rename(columns={header[0]: 'poly_id'})


def pixel_counts(ds):
    """Pixels per polygon id."""
    da = ds['polygon_icechart']
    a = da.values.ravel()
    keep = (a >= 0) & (a < 65535)
    fill = da.attrs.get('_FillValue', da.encoding.get('_FillValue'))
    if fill is not None:
        keep &= (a != fill)
    cnt = np.bincount(a[keep].astype(np.int64))
    ids = np.nonzero(cnt)[0]
    return pd.Series(cnt[ids], index=ids)


def scene_components(path):
    """One row per ice component (A, B, C) of every polygon in one scene."""
    name = os.path.basename(path)
    with xr.open_dataset(path, mask_and_scale=False) as ds:
        codes, px = read_codes(ds), pixel_counts(ds)
    codes['pixels'] = codes['poly_id'].map(px).fillna(0)
    single = (codes['CA'].isna() | (codes['CA'] == -9)) & (codes['CT'] > 0) & (codes['CT'] != 99) & (codes['SA'] > 0)
    codes.loc[single, 'CA'] = codes.loc[single, 'CT']
    out = []
    for k in 'ABC':
        c = codes[['poly_id', 'pixels', f'C{k}', f'S{k}', f'F{k}']].copy()
        c.columns = ['poly_id', 'pixels', 'conc', 'stage', 'form']
        out.append(c[(c['conc'] > 0) & (c['conc'] != 99)].assign(comp=k))
    c = pd.concat(out, ignore_index=True)
    c['scene'] = name
    c['service'] = re.search(r'icechart_(cis|dmi)', name).group(1).upper()
    c['ice'] = c['pixels'] * c['conc'].map(CONC_FRAC).fillna(0)
    c['sod'] = c['stage'].map(SOD_CLASS).fillna(0).astype(int)
    c['floe'] = c['form'].map(FLOE_CLASS).fillna(0).astype(int)
    f = c['form']
    c['floe_fig'] = np.select([c['floe'] > 0, f == 8, f.between(11, 21)], [c['floe'], 7, 8], 9)
    return c[c['ice'] > 0]


def safe_components(path):
    """Wrapper for the worker processes: one bad scene is logged, not fatal."""
    try:
        return scene_components(path), None
    except Exception as e:
        return None, f'{os.path.basename(path)}: {e!r}'

# extract all scenes in parallel
def find_scenes(data, only=None, limit=None):
    files = sorted(glob.glob(os.path.join(data, '**', '*.nc'), recursive=True))
    if only:
        wanted = {n.replace('_polygons.nc', '.nc') for n in open(only).read().split()}
        files = [f for f in files if os.path.basename(f) in wanted]
    if limit:
        files = files[:limit]
    return files


def extract(files, out_dir):
    n_workers = int(os.environ.get('SLURM_CPUS_PER_TASK', 1))
    print(f'extracting {len(files)} scenes with {n_workers} workers', flush=True)
    parts, failed, t0 = [], [], time.time()
    with Pool(n_workers) as pool:
        for i, (df, err) in enumerate(pool.imap_unordered(safe_components, files), 1):
            if err:
                failed.append(err); print('[FAIL]', err, flush=True)
            else:
                parts.append(df)
            if i % 25 == 0 or i == len(files):
                print(f'  {i}/{len(files)} scenes, {(time.time() - t0) / 60:.1f} min', flush=True)
    with open(os.path.join(out_dir, 'failed_scenes.txt'), 'w') as fh:
        fh.write('\n'.join(failed))
    comps = pd.concat(parts, ignore_index=True)
    comps.to_csv(os.path.join(out_dir, 'components.csv.gz'), index=False)
    return comps

# H1 tables
def poly_stats(g):
    tot = g['ice'].sum()
    sod = g[g['sod'] > 0].groupby('sod')['ice'].sum()
    flo = g[g['floe'] > 0].groupby('floe')['ice'].sum()
    both = g[(g['sod'] > 0) & (g['floe'] > 0)]
    return pd.Series({
        'ice': tot,
        'n_comp': len(g),
        'minor_share': 1 - g['ice'].max() / tot,
        'sod_label': len(sod) > 0 and sod.max() / tot >= DOM,
        'floe_label': len(flo) > 0 and flo.max() / tot >= DOM,
        'egg_stage': len(sod) > 0,
        'egg_floe': len(flo) > 0,
        'egg_floe_all': (g['floe'] > 0).all(),
        'pairing_info': both['sod'].nunique() >= 2 and both['floe'].nunique() >= 2,
    })


def wmean(g, col):
    return 100 * (g[col].astype(float) * g['ice']).sum() / g['ice'].sum()


def h1_summary(comps):
    poly = comps.groupby(['service', 'scene', 'poly_id']).apply(poly_stats, include_groups=False).reset_index()
    rows = {}
    for svc, g in list(poly.groupby('service')) + [('ALL', poly)]:
        rows[svc] = {
            'scenes': g['scene'].nunique(), 'ice polygons': len(g),
            '% ice in multi-component polygons': wmean(g.assign(m=g.n_comp > 1), 'm'),
            '% ice conc. ignored by dominant label': wmean(g, 'minor_share'),
            'standard SOD label available (% ice)': wmean(g, 'sod_label'),
            'standard FLOE label available (% ice)': wmean(g, 'floe_label'),
            'egg code: >=1 stage class (% ice)': wmean(g, 'egg_stage'),
            'egg code: >=1 floe class (% ice)': wmean(g, 'egg_floe'),
            'egg code: floe class on every comp. (% ice)': wmean(g, 'egg_floe_all'),
            'pairing not recoverable from marginals (% ice)': wmean(g, 'pairing_info'),
        }
    return pd.DataFrame(rows).round(1)


def entropy(p):
    p = p[p > 0]
    return -(p * np.log2(p)).sum()


def h1_entropy(comps):
    info = {}
    for svc, g in list(comps.groupby('service')) + [('ALL', comps)]:
        b = g[(g['sod'] > 0) & (g['floe'] > 0)]
        j = b.pivot_table(index='sod', columns='floe', values='ice', aggfunc='sum', fill_value=0)
        P = j.values / j.values.sum()
        HF = entropy(P.sum(0)); HS = P.sum(1)
        HFgS = sum(HS[i] * entropy(P[i] / HS[i]) for i in range(len(HS)) if HS[i] > 0)
        info[svc] = {'components': len(b), 'H(F) bits': HF, 'H(F|S) bits': HFgS,
                     'I(S;F) bits': HF - HFgS, 'H(F|S)/H(F)': HFgS / HF if HF > 0 else np.nan}
    return pd.DataFrame(info).round(3)

# H2 tables
FATES = ['labelled as itself', 'labelled as another class', 'masked (no class >=65%)']


def poly_labels(g):
    tot = g['ice'].sum()
    s = g[g['sod'] > 0].groupby('sod')['ice'].sum()
    f = g[g['floe'] > 0].groupby('floe')['ice'].sum()
    return pd.Series({'poly_ice': tot,
                      'sod_lab': s.idxmax() if len(s) and s.max() / tot >= DOM else 0,
                      'floe_lab': f.idxmax() if len(f) and f.max() / tot >= DOM else 0})


def h2_tables(comps):
    labs = comps.groupby(['scene', 'poly_id']).apply(poly_labels, include_groups=False).reset_index()
    labs = labs.merge(comps[['scene', 'service']].drop_duplicates(), on='scene')
    c2 = comps.merge(labs[['scene', 'poly_id', 'sod_lab', 'floe_lab']], on=['scene', 'poly_id'])

    fl = c2[c2['floe'] > 0].copy()
    fl['fate'] = np.select([fl['floe_lab'] == fl['floe'], fl['floe_lab'] == 0], FATES[0::2], FATES[1])

    rows = []
    for svc, g in fl.groupby('service'):
        P = labs[(labs['service'] == svc) & (labs['floe_lab'] > 0)]
        lab_area = P.groupby('floe_lab')['poly_ice'].sum()
        for f, gf in g.groupby('floe'):
            a = gf['ice'].sum()
            r = {'service': svc, 'floe': FLOE_NAMES[f], 'components': len(gf),
                 '% of floe ice (egg code)': 100 * a / g['ice'].sum(),
                 '% of FLOE-label area (standard)': 100 * lab_area.get(f, 0) / lab_area.sum(),
                 '% in B/C components': 100 * gf.loc[gf['comp'] != 'A', 'ice'].sum() / a}
            for fate in FATES:
                r['% ' + fate] = 100 * gf.loc[gf['fate'] == fate, 'ice'].sum() / a
            r['% never seen as its own label'] = 100 - r['% labelled as itself']
            rows.append(r)
    h2 = pd.DataFrame(rows).set_index(['service', 'floe']).round(1)

    labn = {0: 'masked', **FLOE_NAMES}
    confusion = {}
    for svc, g in fl.groupby('service'):
        t = g.pivot_table(index='floe', columns='floe_lab', values='ice', aggfunc='sum', fill_value=0)
        t = t.div(t.sum(1), axis=0).mul(100).round(0)
        t.index = [FLOE_NAMES[i] for i in t.index]; t.columns = [labn[c] for c in t.columns]
        confusion[svc] = t

    b = c2[(c2['sod'] > 0) & (c2['floe'] > 0)].copy()
    b['seen_ice'] = np.where((b['sod_lab'] == b['sod']) & (b['floe_lab'] == b['floe']), b['ice'], 0)
    pairs = b.groupby(['service', 'sod', 'floe']).agg(components=('ice', 'size'), ice_area_px=('ice', 'sum'),
                                                      seen=('seen_ice', 'sum')).reset_index()
    pairs['% seen as (SOD, FLOE) label'] = 100 * pairs['seen'] / pairs['ice_area_px']
    pairs['pair'] = pairs['sod'].map(SOD_NAMES) + ' + ' + pairs['floe'].map(FLOE_NAMES)
    pairs['% of service ice'] = 100 * pairs['ice_area_px'] / pairs.groupby('service')['ice_area_px'].transform('sum')
    pairs = pairs.sort_values(['service', 'ice_area_px'], ascending=[True, False])
    pairs = pairs[['service', 'pair', 'components', '% of service ice', '% seen as (SOD, FLOE) label']].round(1)
    return h2, confusion, pairs

# figures
def fig1_floe_given_stage(comps, path):
    svcs = sorted(comps['service'].unique())
    fig, axes = plt.subplots(1, len(svcs), figsize=(7.5 * len(svcs), 4.2), squeeze=False,
                             gridspec_kw={'wspace': 0.45})
    for ax, svc in zip(axes[0], svcs):
        g = comps[(comps['service'] == svc) & (comps['sod'] > 0)]
        t = g.pivot_table(index='sod', columns='floe_fig', values='ice', aggfunc='sum', fill_value=0)
        t = t.reindex(index=list(SOD_NAMES), columns=list(FLOE_FIG), fill_value=0)
        n = g.groupby('sod').size().reindex(list(SOD_NAMES), fill_value=0)
        p = t.div(t.sum(1).replace(0, np.nan), axis=0) * 100
        im = ax.imshow(p.values, cmap='Blues', vmin=0, vmax=100, aspect='auto')
        for (i, k), v in np.ndenumerate(p.values):
            if np.isfinite(v) and v >= 0.5:
                ax.text(k, i, f'{v:.0f}', ha='center', va='center', fontsize=8, color='white' if v > 60 else 'black')
        ax.set_xticks(range(len(FLOE_FIG)), list(FLOE_FIG.values()), rotation=40, ha='right')
        ax.set_yticks(range(len(SOD_NAMES)), [f'{SOD_NAMES[s]} (n={n[s]})' for s in SOD_NAMES])
        ax.set_title(f'{svc}: floe form given stage (% of ice area)')
        ax.axvline(5.5, color='grey', lw=0.8, ls='--')
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label='% of stage ice area')
    fig.savefig(path, dpi=200, bbox_inches='tight'); plt.close(fig)


def fig2_label_coverage(summary, path):
    cols = ['standard SOD label available (% ice)', 'egg code: >=1 stage class (% ice)',
            'standard FLOE label available (% ice)', 'egg code: >=1 floe class (% ice)']
    labels = ['SOD\nstandard', 'stage\negg code', 'FLOE\nstandard', 'floe\negg code']
    colors = ['#9aa5b1', '#2b6cb0', '#9aa5b1', '#2b6cb0']
    svcs = [s for s in summary.columns if s != 'ALL']
    fig, axes = plt.subplots(1, len(svcs), figsize=(4.6 * len(svcs), 3.4), squeeze=False, sharey=True)
    for ax, svc in zip(axes[0], svcs):
        bars = ax.bar(range(4), summary.loc[cols, svc].values, color=colors)
        ax.bar_label(bars, fmt='%.0f%%', fontsize=9)
        ax.set_xticks(range(4), labels, fontsize=8)
        ax.set_ylim(0, 105); ax.set_title(f'{svc} ({int(summary.loc["scenes", svc])} scenes)')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0][0].set_ylabel('% of ice area with a training label')
    fig.suptitle('Ice area with a label: standard labels, >=65% rule (grey) vs full egg code (blue)', fontsize=10, y=1.02)
    fig.savefig(path, dpi=200, bbox_inches='tight'); plt.close(fig)


def fig3_floe_by_stage(comps, path):
    svcs = sorted(comps['service'].unique())
    g = comps[comps['sod'] > 0].assign(has=lambda d: d['floe'] > 0, fast=lambda d: d['floe_fig'] == 7)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    w = 0.8 / len(svcs)
    for k, svc in enumerate(svcs):
        s = g[g['service'] == svc].groupby('sod').apply(
            lambda d: pd.Series({'size': 100 * (d.ice * d.has).sum() / d.ice.sum(),
                                 'fast': 100 * (d.ice * d.fast).sum() / d.ice.sum()}), include_groups=False)
        s = s.reindex(list(SOD_NAMES))
        x = np.arange(len(SOD_NAMES)) + (k - (len(svcs) - 1) / 2) * w
        ax.bar(x, s['size'], w, label=f'{svc}: floe-size class', color=['#2b6cb0', '#c05621'][k % 2])
        ax.bar(x, s['fast'], w, bottom=s['size'], label=f'{svc}: fast ice', color=['#90cdf4', '#fbd38d'][k % 2])
    ax.set_xticks(range(len(SOD_NAMES)), list(SOD_NAMES.values()))
    ax.set_ylabel('% of stage ice area'); ax.set_ylim(0, 105)
    ax.legend(fontsize=8, frameon=False, loc='lower right'); ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('Floe-size availability by stage of development', fontsize=10)
    fig.savefig(path, dpi=200, bbox_inches='tight'); plt.close(fig)


def fig4_floe_label_fate(h2, path):
    svcs = sorted(h2.index.get_level_values('service').unique())
    colors = dict(zip(FATES, ['#2b6cb0', '#c05621', '#a0aec0']))
    fig, axes = plt.subplots(1, len(svcs), figsize=(5.2 * len(svcs), 3.4), squeeze=False,
                             gridspec_kw={'wspace': 0.45})
    for ax, svc in zip(axes[0], svcs):
        d = h2.loc[svc].reindex([n for n in FLOE_NAMES.values() if n in h2.loc[svc].index])
        left = np.zeros(len(d))
        for fate in FATES:
            v = d['% ' + fate].values
            ax.barh(range(len(d)), v, left=left, color=colors[fate], label=fate); left += v
        ax.set_yticks(range(len(d)), [f'{n} (n={int(k)})' for n, k in zip(d.index, d['components'])])
        ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("% of the floe class's ice area")
        ax.set_title(svc, fontsize=10); ax.spines[['top', 'right']].set_visible(False)
    axes[0][0].legend(fontsize=8, frameon=False, loc='lower left', bbox_to_anchor=(0, -0.45), ncol=3)
    fig.suptitle("Which standard FLOE label does each floe class's ice receive? (65% rule)", fontsize=10)
    fig.savefig(path, dpi=200, bbox_inches='tight'); plt.close(fig)

# main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='folder with the raw .nc scenes')
    ap.add_argument('--out', required=True, help='folder for results')
    ap.add_argument('--limit', type=int, help='only the first N scenes (for testing)')
    ap.add_argument('--only', help='text file with scene names to use (e.g. the 18 from Colab)')
    ap.add_argument('--redo', action='store_true', help='re-extract even if components.csv.gz exists')
    args = ap.parse_args()

    fig_dir = os.path.join(args.out, 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    comps_file = os.path.join(args.out, 'components.csv.gz')
    pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)

    if os.path.exists(comps_file) and not args.redo:
        print('loading', comps_file, flush=True)
        comps = pd.read_csv(comps_file)
    else:
        files = find_scenes(args.data, args.only, args.limit)
        print(len(files), 'scenes found:',
              {s: sum(f'icechart_{s}' in os.path.basename(f) for f in files) for s in ['cis', 'dmi']}, flush=True)
        comps = extract(files, args.out)
    print(f"{comps.scene.nunique()} scenes, {comps.groupby(['scene', 'poly_id']).ngroups} ice polygons, "
          f"{len(comps)} components", flush=True)

    summary = h1_summary(comps)
    info = h1_entropy(comps)
    h2, confusion, pairs = h2_tables(comps)

    summary.to_csv(os.path.join(args.out, 'h1_egg_code_vs_standard_labels.csv'))
    info.to_csv(os.path.join(args.out, 'h1_floe_stage_information.csv'))
    h2.to_csv(os.path.join(args.out, 'h2_floe_label_fate.csv'))
    pairs.to_csv(os.path.join(args.out, 'h2_stage_floe_pairs.csv'), index=False)
    for svc, t in confusion.items():
        t.to_csv(os.path.join(args.out, f'h2_floe_label_confusion_{svc}.csv'))

    fig1_floe_given_stage(comps, os.path.join(fig_dir, 'fig1_floe_given_stage.png'))
    fig2_label_coverage(summary, os.path.join(fig_dir, 'fig2_label_coverage.png'))
    fig3_floe_by_stage(comps, os.path.join(fig_dir, 'fig3_floe_by_stage.png'))
    fig4_floe_label_fate(h2, os.path.join(fig_dir, 'fig4_floe_label_fate.png'))

    print('\n=== H1: standard labels vs egg code ===\n', summary.to_string())
    print('\n=== H1: floe given stage (entropy) ===\n', info.to_string())
    print('\n=== H2: fate of each floe class ===\n', h2.to_string())
    for svc, t in confusion.items():
        print(f'\n=== H2: {svc} floe class -> standard label (% of ice) ===\n', t.to_string())
    print('\n=== H2: (stage, floe) pairs ===\n', pairs.to_string(index=False))
    print('\nsaved tables to', args.out, 'and figures to', fig_dir)


if __name__ == '__main__':
    main()
