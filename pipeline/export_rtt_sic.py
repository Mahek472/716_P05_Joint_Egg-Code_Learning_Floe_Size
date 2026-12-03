#!/usr/bin/env python
"""Save the SIC chart of every ready-to-train scene as a small npz (for the grid check)."""
import os, glob, argparse
import numpy as np
import xarray as xr

ap = argparse.ArgumentParser()
ap.add_argument('--rtt', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
files = sorted(glob.glob(os.path.join(a.rtt, '*_prep.nc')))
for i, f in enumerate(files, 1):
    key = os.path.basename(f).replace('_prep.nc', '')
    with xr.open_dataset(f, mask_and_scale=False) as ds:
        np.savez_compressed(os.path.join(a.out, key + '.npz'), SIC=ds['SIC'].values.astype(np.uint8))
    if i % 50 == 0 or i == len(files):
        print(f'{i}/{len(files)}', flush=True)
