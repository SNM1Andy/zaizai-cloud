"""CPU smoke test on random tensors: build each arm, run loss_parts forward/backward, print parameter counts."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from cloud import model as cm  # noqa: E402

torch.manual_seed(0)
B, N = 8, 24


def rand_states(n):
    x = torch.randint(0, 256, (B, n))
    x[:, n - 4:] = cm.PAD  # right padding
    return x


pre, post, action = rand_states(N), rand_states(N), rand_states(12)
cands = torch.stack([rand_states(N) for _ in range(10)], dim=1)

for name in cm.ARMS:
    lam = 0.05 if name in cm.COV_LOSS_ARMS else None
    arm = cm.make_arm(name, 1234, lambda_cov=lam)
    total, pred, hinge, nce, cov = cm.loss_parts(arm, pre, action, post)
    total.backward()
    cm.after_step(arm)
    s = cm.scores(arm, pre, action, cands)
    print(f'{name:3s} params(total, nominal, effective)={cm.parameter_counts(arm)} '
          f'loss={total.item():.4f} pred={pred.item():.4f} hinge={hinge.item():.4f} '
          f'nce={nce.item():.4f} cov={cov.item():.4f} scores={tuple(s.shape)}')
print('smoke OK')
