#!/usr/bin/env python
"""
Result figures and summary tables from the train_bc.py eval results (run_pipeline.sh report and
ablreport call it).

  python pipeline/make_report.py --eval A=eval_A.json --eval B=eval_B.json ... \
        [--dir A=evaldir_A ...]                (eval --save-dir folders: failure analysis, maps)
        [--run B=results/logs/history_B.json ...]  (history.json or its run folder: training curves)
        --pair B:C --pair B2:C2 ...            (paired bootstrap, second minus first)
        --fig-dir results/figures --table-dir results/tables [--fig-prefix ablations_] \
        [--out report.html]                    (optional HTML page with everything; not committed)

The text summary of all key numbers is printed (run_pipeline.sh saves it as
results/report_summary.txt and results/ablations_summary.txt).

--fig-dir: every figure as a PNG (200 dpi). --fig-prefix goes in front of every PNG/CSV name.
  composition_error.png            ice-composition L1 per model and polygon group   (README Fig. 5)
  class_shares.png                 share of test ice per class, egg code vs models  (README Fig. 6)
  ablations_composition_error.png  composition_error with --fig-prefix ablations_   (README Fig. 7)
  maps_<service>_<date>.png        output maps of the two worst, median and best test scenes of the
                                   last --maps model (needs --dir)                  (README Figs. 8-9)
  training_curves.png              validation losses (needs --run)
  systematic_shifts.png            predicted minus egg-code share per class (needs --dir)
--table-dir: every summary table as a CSV.
  bootstrap.csv                    paired bootstrap of each --pair
  official.csv, official_icecond.csv   AutoICE scores (plain argmax / ice-conditional decision)
  composition_L1.csv               composition error per service, chart and polygon group
  class_shares.csv                 % of ice per class, egg code and models
  sharpness.csv                    per-pixel confidence
  joint_L1_per_scene.csv           JOINT composition error per test scene
"""
import os, io, json, base64, argparse, html as H

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

SOD = ['new', 'young', 'thin FYI', 'thick FYI', 'old']
FLOE = ['cake', 'small', 'medium', 'big', 'vast', 'bergs']
GROUPS = ['all', 'pairing_unrecoverable', 'pairing_recoverable']
PALETTE = ['#4C78A8', '#F58518', '#54A24B', '#E45756', '#72B7B2', '#B279A2', '#9D755D']
FLOE_CMAP = ListedColormap(['#08306b', '#f0e442', '#e69f00', '#d55e00', '#56b4e9', '#009e73', '#cc79a7'])
SOD_CMAP = ListedColormap(['#08306b', '#fde725', '#5ec962', '#21918c', '#9ecae1', '#c51b7d'])
CAKE_CMAP = plt.get_cmap('magma').copy()
for _c in (FLOE_CMAP, SOD_CMAP, CAKE_CMAP):
    _c.set_bad('#c8c8c8')                     # masked (land / no data / too much unknown) = grey


FIG_DIR, FIG_PREFIX = None, ''                # set from --fig-dir / --fig-prefix in main()


def img(fig, name=None):
    if FIG_DIR and name:
        os.makedirs(FIG_DIR, exist_ok=True)
        fig.savefig(os.path.join(FIG_DIR, FIG_PREFIX + name + '.png'), dpi=200, bbox_inches='tight')
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=110, bbox_inches='tight')
    plt.close(fig)
    return f'<img alt="figure" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def tbl(df, digits=3):
    return df.to_html(float_format=lambda v: f'{v:.{digits}f}', na_rep='–', border=0, classes='t')


def wmean(x, w):
    w = np.asarray(w, float)
    return float(np.sum(np.asarray(x) * w) / w.sum()) if w.sum() > 0 else np.nan


# ------------------------------------------------------------------------------------------
def scene_l1(res, keys, c, g):
    num = den = 0.0
    for k in keys:
        v = res['per_scene'][k]
        if c in v:
            num += v[c][g][0]; den += v[c][g][1]
    return num / den if den else np.nan


def bootstrap(rx, ry, c, g, n=2000, seed=0):
    keys = sorted(set(rx['per_scene']) & set(ry['per_scene']))
    rng = np.random.default_rng(seed)
    obs = scene_l1(ry, keys, c, g) - scene_l1(rx, keys, c, g)
    d = []
    for _ in range(n):
        ks = [keys[i] for i in rng.integers(len(keys), size=len(keys))]
        d.append(scene_l1(ry, ks, c, g) - scene_l1(rx, ks, c, g))
    d = np.array(d)
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return obs, lo, hi, float(np.mean(d < 0))


# ------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', action='append', required=True, help='NAME=eval.json')
    ap.add_argument('--dir', action='append', default=[], help='NAME=eval save dir')
    ap.add_argument('--run', action='append', default=[], help='NAME=history.json, or the training run dir holding it')
    ap.add_argument('--pair', action='append', default=[], help='X:Y, bootstrap Y minus X')
    ap.add_argument('--maps', default=None, help='models to show in the maps (comma list, default all)')
    ap.add_argument('--out', help='also write one self-contained HTML page with every section (optional)')
    ap.add_argument('--fig-dir', help='also save every figure as a PNG here (e.g. report/figures)')
    ap.add_argument('--fig-prefix', default='', help='put in front of every PNG and CSV name (e.g. ablations_)')
    ap.add_argument('--table-dir', help='also save every summary table as a CSV here (e.g. results/tables)')
    a = ap.parse_args()
    global FIG_DIR, FIG_PREFIX
    FIG_DIR, FIG_PREFIX = a.fig_dir, a.fig_prefix

    def save_table(df, name):
        if a.table_dir:
            os.makedirs(a.table_dir, exist_ok=True)
            df.to_csv(os.path.join(a.table_dir, a.fig_prefix + name + '.csv'))

    res = {k: json.load(open(v)) for k, v in (s.split('=', 1) for s in a.eval)}
    dirs = dict(s.split('=', 1) for s in a.dir)
    runs = dict(s.split('=', 1) for s in a.run)
    names = list(res)
    col = {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(names)}
    parts, summary = [], []

    def sec(title, body): parts.append(f'<section><h2>{H.escape(title)}</h2>{body}</section>')

    # ---------------- 1. decision criterion ----------------
    rows = []
    for p in a.pair:
        x, y = p.split(':')
        for c, g in [('JOINT', 'pairing_unrecoverable'), ('JOINT', 'pairing_recoverable'), ('JOINT', 'all'),
                     ('FLOE', 'all'), ('SOD', 'all')]:
            obs, lo, hi, pb = bootstrap(res[x], res[y], c, g)
            rows.append({'comparison': f'{y} - {x}', 'chart': c, 'polygons': g, 'difference': obs,
                         'CI 2.5%': lo, 'CI 97.5%': hi, f'P(second better)': pb,
                         'significant': 'yes' if hi < 0 or lo > 0 else 'no'})
    dec = pd.DataFrame(rows)
    sec('1. Decision criterion: paired bootstrap over the 20 test scenes',
        '<p>Difference in ice-composition L1 error (lower is better), second model minus first. '
        'Negative = second model better. "Significant" = the 95% interval excludes 0. '
        'The pre-registered criterion is the <b>JOINT, pairing_unrecoverable</b> row for B → C.</p>' + tbl(dec.set_index(['comparison', 'chart', 'polygons'])))
    save_table(dec.set_index(['comparison', 'chart', 'polygons']), 'bootstrap')
    summary.append('DECISION (bootstrap)\n' + dec.round(3).to_string(index=False))

    # ---------------- 2. official scores ----------------
    body = ''
    for key, label in [('official', 'plain argmax (as AutoICE)'),
                       ('official_icecond', 'ice-conditional (water only where predicted SIC = 0)')]:
        if not all(key in res[n] for n in names):
            continue
        t = pd.DataFrame({n: {f'{s} {m}': res[n][key][s][m] for s in ['ALL', 'CIS', 'DMI'] if s in res[n][key]
                              for m in ['SIC_R2', 'SOD_F1', 'FLOE_F1', 'combined']} for n in names})
        body += f'<h3>Decision rule: {label}</h3>' + tbl(t, 1)
        summary.append(f'OFFICIAL ({key})\n' + t.round(1).to_string())
        save_table(t, key)
        pc = pd.DataFrame({n: {FLOE[int(k) - 1] if int(k) > 0 else 'water': v
                               for k, v in res[n][key]['ALL']['FLOE_F1_per_class'].items()} for n in names})
        body += '<p>FLOE F1 per class (ALL):</p>' + tbl(pc, 1)
        sc = pd.DataFrame({n: {SOD[int(k) - 1] if 0 < int(k) <= 5 else ('water' if int(k) == 0 else str(k)): v
                               for k, v in res[n][key]['ALL']['SOD_F1_per_class'].items()} for n in names})
        body += '<p>SOD F1 per class (ALL):</p>' + tbl(sc, 1)
    sec('2. Official AutoICE-style scores (per pixel, against the dominant-label charts)', body)

    # ---------------- 3. composition L1 ----------------
    rows = {}
    for n in names:
        for s, cs in res[n]['composition_L1'].items():
            for c, g in cs.items():
                for gg, v in g.items():
                    rows.setdefault((s, c, gg), {})[n] = v
    l1 = pd.DataFrame(rows).T
    l1.index.names = ['service', 'chart', 'polygons']
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, c in zip(axes, ['SOD', 'FLOE', 'JOINT']):
        x = np.arange(len(GROUPS)); wdt = 0.8 / len(names)
        for i, n in enumerate(names):
            ax.bar(x + i * wdt, [l1.loc[('ALL', c, g), n] for g in GROUPS], wdt, label=n, color=col[n])
        ax.set_xticks(x + wdt * (len(names) - 1) / 2, ['all', 'unrecoverable', 'recoverable'])
        ax.set_title(c); ax.grid(axis='y', alpha=.3)
    axes[0].set_ylabel('ice-composition L1 (0–2)'); axes[-1].legend(frameon=False)
    sec('3. Polygon ice-composition error (main metric)',
        '<p>For each test polygon: average the predicted probabilities over its pixels, drop water, rescale the ice '
        'classes to 100%, and take the L1 distance to the egg code\'s ice composition (0 = identical, 2 = no overlap). '
        'Averaged over polygons weighted by ice area. Polygons with more than 20% unknown classes are skipped.</p>'
        + img(fig, 'composition_error') + tbl(l1))
    save_table(l1, 'composition_L1')
    summary.append('COMPOSITION L1\n' + l1.round(3).to_string())

    # ---------------- 4. class shares ----------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    for ax, c, cls in [(axes[0], 'SOD', SOD), (axes[1], 'FLOE', FLOE)]:
        egg = [res[names[0]]['composition']['ALL'][c][k]['egg_%'] for k in cls]
        x = np.arange(len(cls)); wdt = 0.8 / (len(names) + 1)
        ax.bar(x, egg, wdt, color='#333333', label='egg code')
        for i, n in enumerate(names):
            ax.bar(x + (i + 1) * wdt, [res[n]['composition']['ALL'][c][k]['pred_%'] for k in cls], wdt, color=col[n], label=n)
        ax.set_xticks(x + wdt * len(names) / 2, cls); ax.set_ylabel('% of ice'); ax.set_title(c)
        ax.grid(axis='y', alpha=.3)
    axes[1].legend(frameon=False)
    share = pd.DataFrame({('egg code' if n is None else n): {f'{c} {k}': (res[names[0]]['composition']['ALL'][c][k]['egg_%'] if n is None
                                                                      else res[n]['composition']['ALL'][c][k]['pred_%'])
                                                         for c, cls in [('SOD', SOD), ('FLOE', FLOE)] for k in cls}
                          for n in [None] + names})
    sec('4. Share of ice per class (all test polygons)', img(fig, 'class_shares') + tbl(share, 1))
    save_table(share, 'class_shares')
    summary.append('CLASS SHARES (% of ice)\n' + share.round(1).to_string())

    # ---------------- 5. training curves ----------------
    if runs:
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.2))
        for n, d in runs.items():
            hp = d if d.endswith('.json') else os.path.join(d, 'history.json')
            if not os.path.exists(hp):
                continue
            hist = json.load(open(hp))
            its = [h['iter'] for h in hist]
            for ax, c in zip(axes, ['SIC', 'SOD', 'FLOE', 'JOINT']):
                v = [h['val_parts'].get(c, np.nan) for h in hist]
                if not np.all(np.isnan(v)):
                    ax.plot(its, v, marker='.', label=n, color=col.get(n, None))
        for ax, c in zip(axes, ['SIC (MSE)', 'SOD (KL)', 'FLOE (KL)', 'JOINT (KL)']):
            ax.set_title(c); ax.set_xlabel('iteration'); ax.grid(alpha=.3)
        axes[0].legend(frameon=False)
        sec('5. Validation losses during training (26 held-out training scenes)', img(fig, 'training_curves'))

    # ---------------- 6. failure analysis ----------------
    polys = {}
    for n, d in dirs.items():
        p = os.path.join(d, 'polygons.csv.gz')
        if os.path.exists(p):
            df = pd.read_csv(p)
            df['w'] = df.pixels * df.ct * df.ok
            polys[n] = df[df.ok]
    body = ''
    if polys:
        # 6a by number of ice classes in the egg code
        rows = {}
        for n, df in polys.items():
            for c in ['SOD', 'FLOE', 'JOINT']:
                g = df[df.chart == c]
                for k, gg in g.groupby(np.minimum(g.n_cls, 3)):
                    rows.setdefault((c, f'{k}{"+" if k == 3 else ""} classes'), {})[n] = wmean(gg.l1, gg.w)
        t = pd.DataFrame(rows).T
        body += '<h3>6a. Error by how mixed the polygon is (number of ice classes ≥ 5% in the egg code)</h3>' + tbl(t)
        summary.append('L1 BY NUMBER OF CLASSES\n' + t.round(3).to_string())

        # 6b by dominant egg class
        for c, cls in [('FLOE', FLOE), ('SOD', SOD)]:
            rows = {}
            for n, df in polys.items():
                g = df[df.chart == c]
                for k, gg in g.groupby('egg_dom'):
                    rows.setdefault(cls[int(k) - 1], {})[n] = wmean(gg.l1, gg.w)
                    rows[cls[int(k) - 1]]['ice area %'] = 100 * gg.w.sum() / g.w.sum()
            t = pd.DataFrame(rows).T
            body += f'<h3>6b. {c} error by the egg code\'s largest class</h3>' + tbl(t)
            summary.append(f'{c} L1 BY DOMINANT EGG CLASS\n' + t.round(3).to_string())

        # 6c by polygon size
        rows = {}
        for n, df in polys.items():
            g = df[df.chart == 'FLOE'].copy()
            g['size'] = pd.qcut(g.pixels, 4, labels=['smallest 25%', '25–50%', '50–75%', 'largest 25%'])
            for k, gg in g.groupby('size', observed=True):
                rows.setdefault(k, {})[n] = wmean(gg.l1, gg.w)
        t = pd.DataFrame(rows).T
        body += '<h3>6c. FLOE error by polygon size (pixels at 800 m)</h3>' + tbl(t)

        # 6d systematic shifts: weighted mean of (predicted - egg) share per class
        fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
        for ax, c, cls in [(axes[0], 'SOD', SOD), (axes[1], 'FLOE', FLOE)]:
            x = np.arange(len(cls)); wdt = 0.8 / len(polys)
            for i, (n, df) in enumerate(polys.items()):
                g = df[df.chart == c]
                ax.bar(x + i * wdt, [100 * wmean(g[f'p{k + 1}'] - g[f'e{k + 1}'], g.w) for k in range(len(cls))],
                       wdt, color=col.get(n), label=n)
            ax.axhline(0, color='k', lw=.8); ax.set_xticks(x + wdt * (len(polys) - 1) / 2, cls)
            ax.set_ylabel('predicted − egg (% of ice)'); ax.set_title(c); ax.grid(axis='y', alpha=.3)
        axes[1].legend(frameon=False)
        body += ('<h3>6d. Systematic shifts: where the ice goes (predicted minus egg-code share, per polygon, ice-weighted)</h3>'
                 '<p>Bars above 0 = class over-predicted, below 0 = under-predicted.</p>' + img(fig, 'systematic_shifts'))

    # 6e sharpness
    if all('sharpness' in res[n] for n in names):
        t = pd.DataFrame({n: {f'{s} {c} {m}': v for s, cs in res[n]['sharpness'].items() for c, mv in cs.items()
                              for m, v in mv.items()} for n in names})
        body += ('<h3>6e. How decided are the per-pixel predictions?</h3><p>Mean highest ice-class probability per ice pixel '
                 '(1 = completely sure) and normalised entropy (0 = sure, 1 = uniform). Proportion training could make '
                 'pixels blurry (right on average, undecided per pixel); this checks it.</p>' + tbl(t))
        summary.append('SHARPNESS\n' + t.round(3).to_string())
        save_table(t, 'sharpness')

    # 6f per scene
    keys = sorted(res[names[0]]['per_scene'])
    t = pd.DataFrame({n: {k: scene_l1(res[n], [k], 'JOINT', 'all') for k in keys} for n in names})
    t['service'] = [res[names[0]]['per_scene'][k]['service'] for k in keys]
    t['ice px'] = [res[names[0]]['per_scene'][k].get('JOINT', {}).get('all', [0, 0])[1] for k in keys]
    body += '<h3>6f. JOINT error per test scene</h3>' + tbl(t.sort_values(names[-1], ascending=False))
    summary.append('JOINT L1 PER SCENE\n' + t.round(3).to_string())
    save_table(t, 'joint_L1_per_scene')
    if body:
        sec('6. Where the models fail', body)

    # ---------------- 7. maps ----------------
    map_models = [m for m in (a.maps.split(',') if a.maps else names) if m in dirs]
    if map_models:
        ref = map_models[-1]
        sc = t.dropna(subset=[ref])
        sc = sc[sc['ice px'] > sc['ice px'].median() * 0.3]
        picks = list(dict.fromkeys(list(sc.sort_values(ref).index[[-1, -2, len(sc) // 2, 0]])))
        body = ('<p>Scenes chosen by the last model\'s JOINT error: two worst, median, best. Floe maps show the most likely '
                'ice class wherever predicted SIC ≥ 0.5 (dark blue = water). The egg-code map shows each polygon\'s largest '
                'class; grey = land / no data / too much unknown.</p>')
        for key in picks:
            ncol = 3 + len(map_models)
            fig, axes = plt.subplots(2, ncol, figsize=(2.9 * ncol, 6.2))
            m0 = np.load(os.path.join(dirs[map_models[0]], 'maps', key + '.npz'))
            poly, ct = m0['poly'], m0['ct']
            valid = poly >= 0
            pid = np.maximum(poly, 0)

            def egg_map(arr, use):
                comp = arr[:, 1:] / np.maximum(arr[:, 1:].sum(1, keepdims=True), 1e-6)
                dom = np.where(ct > 0, comp.argmax(1) + 1, 0).astype(float)
                out = dom[pid]; out[~valid | ~use[pid]] = np.nan
                return out, comp

            efl, ecomp = egg_map(m0['egg_floe'], m0['use_floe'])
            esd, _ = egg_map(m0['egg_sod'], m0['use_sod'])
            ecake = np.where(valid & m0['use_floe'][pid] & (ct[pid] > 0), ecomp[pid, 0], np.nan)
            for r, (title, egg, cmap, field, vmax) in enumerate([('FLOE', efl, FLOE_CMAP, 'floe_cls', 6),
                                                                  ('SOD', esd, SOD_CMAP, 'sod_cls', 5)]):
                axes[r, 0].imshow(m0['sar'].astype(float), cmap='gray'); axes[r, 0].set_title('SAR (HH)')
                axes[r, 1].imshow(egg, cmap=cmap, vmin=0, vmax=vmax, interpolation='nearest')
                axes[r, 1].set_title(f'egg code {title}')
                for j, n in enumerate(map_models):
                    m = np.load(os.path.join(dirs[n], 'maps', key + '.npz'))
                    v = m[field].astype(float); v[~valid] = np.nan
                    axes[r, 2 + j].imshow(v, cmap=cmap, vmin=0, vmax=vmax, interpolation='nearest')
                    axes[r, 2 + j].set_title(f'{n} {title}')
                if r == 0:
                    axes[r, -1].imshow(ecake, cmap=CAKE_CMAP, vmin=0, vmax=1); axes[r, -1].set_title('egg: cake share')
                else:
                    mlast = np.load(os.path.join(dirs[ref], 'maps', key + '.npz'))
                    v = mlast['cake'].astype(float); v[~valid] = np.nan
                    axes[r, -1].imshow(v, cmap=CAKE_CMAP, vmin=0, vmax=1); axes[r, -1].set_title(f'{ref}: cake prob.')
            for ax in axes.ravel():
                ax.set_xticks([]); ax.set_yticks([])
            png = f'maps_{key.rsplit("_", 1)[1]}_{key[:8]}'          # e.g. maps_cis_20180623
            body += f'<h3>{H.escape(key)} — JOINT L1: ' + ', '.join(f'{n} {t.loc[key, n]:.2f}' for n in names) + '</h3>' + img(fig, png)
        body += ('<p>Floe colours: dark blue water, yellow cake, orange small, red medium, light blue big, green vast, '
                 'pink bergs. Stage colours: dark blue water, yellow new, green young, teal thin FYI, '
                 'pale blue thick FYI, magenta old. Grey = land / no data / too much unknown.</p>')
        sec('7. Output maps', body)

    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Sea Ice Evaluation</title>
<style>
:root{{--bg:#fff;--fg:#1d1d1f;--muted:#666;--line:#ddd;--head:#f4f4f6}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#141416;--fg:#e8e8ea;--muted:#9a9aa0;--line:#333;--head:#1e1e22}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:1400px;margin:0 auto;padding:16px}}
h1{{font-size:24px}} h2{{font-size:19px;border-bottom:1px solid var(--line);padding-bottom:4px;margin-top:36px}}
h3{{font-size:15px;margin-top:22px}} p{{color:var(--muted);max-width:900px}}
img{{max-width:100%;height:auto;background:#fff;border-radius:4px}}
.t{{border-collapse:collapse;font-size:13px;margin:8px 0;display:block;overflow-x:auto}}
.t th,.t td{{border-bottom:1px solid var(--line);padding:3px 10px;text-align:right;white-space:nowrap}}
.t thead th{{background:var(--head)}}
</style></head><body>
<h1>Sea ice floe/stage proportion learning — evaluation of {", ".join(names)}</h1>
<p>A = pretrained MMSeaIce (dominant labels). B = separate stage and floe proportion heads. C = joint stage×floe head.
B2/C2 = same with SIC loss weight 5 and 3,000 iterations. All evaluated on the 20 AutoICE test scenes.</p>
{"".join(parts)}</body></html>'''
    print('\n\n'.join(summary))
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as fh:
            fh.write(page)
        print(f'\nreport written to {a.out}')


if __name__ == '__main__':
    main()
