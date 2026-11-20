"""Evaluate saved 50-epoch checkpoints on unaugmented train/test data, no updates."""
import json
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
import validate_coordinate_hfd as v

torch.set_num_threads(6)
torch.backends.cuda.matmul.allow_tf32 = False
assert torch.cuda.is_available()
loaders = {name: DataLoader(datasets.CIFAR10(v.DATA, train=train, download=False,
                transform=v.c.test_transform), batch_size=512, shuffle=False,
                num_workers=4, persistent_workers=True, pin_memory=True,
                generator=torch.Generator().manual_seed(999))
           for name, train in [('train', True), ('test', False)]}
result = {}
with v.forbid_reverse_mode():
    for seed in v.c.SEEDS:
        for method in ['hfd', 'adamw']:
            name = f'{method}_seed_{seed}'
            state = torch.load(v.OUT/(name+'_final.pt'), weights_only=True, map_location='cuda')
            model = v.c.ResidualMLP().cuda().requires_grad_(False)
            model.load_state_dict(state['model'])
            metrics = {split: v.evaluate(model, loader) for split, loader in loaders.items()}
            recorded = json.loads((v.OUT/(name+'.json')).read_text())
            assert abs(metrics['test']['accuracy']-recorded['final_test_accuracy']) < 1e-12
            metrics['accuracy_generalization_gap_pp'] = 100*(metrics['train']['accuracy']-metrics['test']['accuracy'])
            result[name] = metrics
            print(name, json.dumps(metrics), flush=True)
            v.save('final_clean_evaluation.json', result)
