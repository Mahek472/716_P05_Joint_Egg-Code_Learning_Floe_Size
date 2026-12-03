#!/usr/bin/env python
"""Tests for variant F and the EMD loss in train_bc.py. Run from pipeline/."""
import torch
import torch.nn as nn
import train_bc as T

torch.manual_seed(0)
C_FEAT = 8


class Head(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.feature_out = nn.Conv2d(C_FEAT, k, 1)

    def forward(self, h):
        return self.feature_out(h)


class FakeBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.sod_feature_map = Head(1 + T.N_STAGE)
        self.floe_feature_map = Head(1 + T.N_FLOE)
        self.regression_layer = nn.Linear(C_FEAT, 1)


base = FakeBase()
h = torch.randn(2, C_FEAT, 3, 4)
net = T.PropNet(base, 'F')
net.features = lambda x: h
with torch.no_grad():
    out = net(h)
pj = out['JOINT']
print('F output shape', tuple(pj.shape))
assert pj.shape[1] == 1 + T.N_STAGE * T.N_FLOE
assert torch.allclose(pj.sum(1), torch.ones_like(pj[:, 0]), atol=1e-5), 'joint must sum to 1'
assert torch.allclose(out['SOD'].sum(1), torch.ones_like(pj[:, 0]), atol=1e-5)
assert torch.allclose(out['FLOE'].sum(1), torch.ones_like(pj[:, 0]), atol=1e-5)

with torch.no_grad():
    ps = torch.softmax(base.sod_feature_map(h), 1)
    pf = torch.softmax(base.floe_feature_map(h)[:, 1:], 1)
pairs = pj[:, 1:].unflatten(1, (T.N_STAGE, T.N_FLOE))
want = ps[:, 1:, None] * pf[:, None]
assert torch.allclose(pj[:, 0], ps[:, 0], atol=1e-5), 'water = pretrained SOD water at init'
assert torch.allclose(pairs, want, atol=1e-5), 'pairs = q(s) q(f) at init'
print('factorised head: sums to 1, starts at independence  OK')

# EMD
K = 1 + T.N_STAGE * T.N_FLOE
def joint(stage, floe_probs, water=0.0):
    v = torch.zeros(K); v[0] = water
    for f, p in floe_probs.items():
        v[1 + stage * T.N_FLOE + f] = p * (1 - water)
    return v

VAST, BIG, CAKE = 4, 3, 0
t = torch.stack([joint(3, {VAST: 1.0}, 0.2)] * 3)
p = torch.stack([joint(3, {VAST: 1.0}, 0.2), joint(3, {BIG: 1.0}, 0.2), joint(3, {CAKE: 1.0}, 0.2)])
cnt = torch.ones(3); use = torch.ones(3, dtype=torch.bool)
e = [float(T.emd_loss(p[i:i + 1], cnt[:1], t[i:i + 1], use[:1])) for i in range(3)]
print(f'EMD  vast->vast {e[0]:.3f}  vast->big {e[1]:.3f}  vast->cake {e[2]:.3f}')
assert e[0] < 1e-6 and 0 < e[1] < e[2], 'EMD must grow with ordinal distance'
tb = joint(2, {5: 1.0}, 0.0)[None]
assert float(T.emd_loss(tb, cnt[:1], tb, use[:1])) == 0.0
print('EMD: zero when equal, grows with ordinal distance  OK')
print('PASSED')
