#!/usr/bin/env python
"""Test for the OT pseudo-labels in train_bc.py (variant D). Run from pipeline/."""
import torch
import train_bc as T

torch.manual_seed(0)
K = 4
# poly 0: 6 px, 50/50 class 1/2; poly 1: 4 px, 25% water, 75% class 3
target = torch.tensor([[0.0, 0.5, 0.5, 0.0], [0.25, 0.0, 0.0, 0.75]])
use = torch.tensor([True, True])
poly = torch.tensor([[[0, 0, 0, 0, 0, 0, 1, 1, 1, 1]]])
logits = torch.randn(1, K, 1, 10) * 0.1
logits[0, 1, 0, 0:3] += 2.0
logits[0, 2, 0, 3:6] += 2.0
prob = torch.softmax(logits, 1)

m = poly >= 0
idx = poly[m]; pr = prob.permute(0, 2, 3, 1)[m]
uniq, inv = torch.unique(idx, return_inverse=True)
t = target[uniq]
logt = torch.where(t > 0, torch.log(t.clamp_min(1e-12)), torch.full_like(t, -1e4))
logn = torch.log(torch.bincount(inv).float())[:, None]
logQ = torch.log(pr) / 0.5
for _ in range(50):
    logQ = logQ + (logt + logn - T.scatter_logsumexp(logQ, inv, len(uniq)))[inv]
    logQ = logQ - torch.logsumexp(logQ, 1, keepdim=True)
Q = logQ.exp()

print('Q (rows = pixels, cols = classes):'); print(Q.round(decimals=2))
totals = torch.zeros(len(uniq), K).index_add_(0, inv, Q)
want = target * torch.bincount(inv)[:, None]
print('class totals per polygon:', totals.round(decimals=2).tolist(), ' wanted:', want.tolist())
assert torch.allclose(Q.sum(1), torch.ones(10), atol=1e-4), 'pixels must sum to 1'
assert torch.allclose(totals, want, atol=1e-2), 'class totals must match the egg code'
assert Q[:6, [0, 3]].max() < 1e-3 and Q[6:, [1, 2]].max() < 1e-3, 'absent classes must get nothing'
assert Q[0:3, 1].min() > 0.5 and Q[3:6, 2].min() > 0.5, 'model should decide where each class goes'

loss = T.ot_loss(prob.requires_grad_(), poly, target, use, eps=0.5, iters=5, hard=False)
loss.backward()
print('ot_loss', float(loss), ' gradient ok:', prob.grad is not None and torch.isfinite(prob.grad).all().item())
print('ALL OT CHECKS PASSED')
