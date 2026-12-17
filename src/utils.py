from pathlib import Path
import random
import torch
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
C = yaml.safe_load((ROOT/'configs/config.yaml').read_text(encoding='utf8'))
IDS = C['classes']
R = ROOT/'results'
CK = ROOT/'checkpoints'
for path in [CK, *(R/d for d in ('figures','metrics','comparisons','generated_images'))]:
    path.mkdir(parents=True, exist_ok=True)


def setup():
    torch.set_num_threads(4)
    random.seed(C['seed'])
    np.random.seed(C['seed'])
    torch.manual_seed(C['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        limit = 11*1024**3/torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(.85,limit))
        return 'cuda'
    return 'cpu'


def sync(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()


def save(obj,path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)
