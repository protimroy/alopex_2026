"""Mechanical checks without autograd: source fidelity, coverage, actuator parity."""
import json
from pathlib import Path
import math
import torch
import coordinate_hfd_v1_core as c

base = Path(__file__).parent
notebook = json.loads((base/'coordinate_hfd_v1_cifar10_rtx3080.ipynb').read_text())
expected = '# Extracted verbatim from notebook definition cells; generated for audited execution.\n' + '\n\n'.join(
    ''.join(notebook['cells'][i]['source']) for i in list(range(1,11))+[12,13])
assert (base/'coordinate_hfd_v1_core.py').read_text() == expected

schedule = c.CyclicCoordinateSchedule(512, c.K_LIST, 1523)
hist = [torch.zeros(512, dtype=torch.long) for _ in c.K_LIST]
for step in range(128):
    for i, rows in enumerate(schedule.next('cpu')):
        assert len(rows.unique()) == c.K_LIST[i]
        hist[i][rows] += 1
for i, counts in enumerate(hist):
    assert torch.all(counts == 128*c.K_LIST[i]//512)

torch.manual_seed(17)
a = c.ResidualMLP(width=8, hidden_stages=3)
b = c.ResidualMLP(width=8, hidden_stages=3)
b.load_state_dict(a.state_dict())
actuator = c.CoordinateHFDAdam(a)
reference = torch.optim.AdamW([
    {'params': [p for p in b.parameters() if p.ndim > 1], 'weight_decay': .01},
    {'params': [p for p in b.parameters() if p.ndim == 1], 'weight_decay': 0.},
], lr=.006, betas=(.9,.999), eps=1e-8)
max_error = 0.
for step in range(1,21):
    grads = [torch.randn_like(p) if step % 3 else torch.zeros_like(p) for p in a.parameters()]
    lr = c.cosine_lr(.006, step, 20)
    actuator.step(grads, lr)
    for p, grad in zip(b.parameters(), grads): p.grad = grad.clone()
    for group in reference.param_groups: group['lr'] = lr
    reference.step()
    for p, q in zip(a.parameters(), b.parameters()):
        max_error = max(max_error, (p-q).abs().max().item())
        torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-7)

result = {'core_matches_notebook_verbatim': True, 'cyclic_coverage_128_steps_passed': True,
          'actuator_matches_bias_excluded_adamw_20_steps': True,
          'actuator_max_absolute_error': max_error,
          'autograd_used': False}
(base.parent/'hfd_cifar10_results'/'mechanical_checks.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
