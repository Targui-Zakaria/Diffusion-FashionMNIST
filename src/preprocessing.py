import torch
from torch.utils.data import TensorDataset,DataLoader
from .dataset import raw,indices
from .utils import IDS,C


def normalize(x):
    return x.float()/127.5-1


def datasets():
    x,y = raw()
    u,v = raw(False)
    mask = torch.isin(v,torch.tensor(IDS))
    return (*(TensorDataset(normalize(x[i]),y[i]) for i in indices(y)),
            TensorDataset(normalize(u[mask]),v[mask]))


def loaders(epoch=0):
    return tuple(DataLoader(ds,batch_size=C['batch'],shuffle=i==0,
                 generator=torch.Generator().manual_seed(C['seed']+epoch))
                 for i,ds in enumerate(datasets()))
