import gzip
import hashlib
import urllib.request
import numpy as np
import torch
from .utils import ROOT, IDS, C

DIGESTS = ['8d4fb7e6c68d591d4c3dfef9ec88bf0d','25c81989df183df01b3e8a0aad5dffbe',
           'bef4ecab320f06d8554ea6380940ec79','bb300cfdad3c16e7a12a480ee83cd310']


def raw(train=True):
    folder = ROOT/'data/raw'
    folder.mkdir(exist_ok=True)
    arrays = []
    for i,part in enumerate(['images-idx3','labels-idx1']):
        name = ('train' if train else 't10k')+'-'+part+'-ubyte.gz'
        path = folder/name
        expected = DIGESTS[i+2*int(not train)]
        if not path.exists():
            for mirror in ['https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/',
                           'https://storage.googleapis.com/tensorflow/tf-keras-datasets/']:
                try:
                    with urllib.request.urlopen(mirror+name,timeout=60) as response:
                        content = response.read()
                    if hashlib.md5(content).hexdigest()==expected:
                        path.write_bytes(content)
                        break
                except OSError as exc:
                    print(exc)
        content = path.read_bytes()
        if hashlib.md5(content).hexdigest()!=expected:
            raise ValueError(f'Archive corrompue {name}')
        arrays.append(torch.from_numpy(np.frombuffer(gzip.decompress(content),
                            np.uint8,offset=8 if i else 16).copy()))
    return arrays[0].reshape(-1,1,28,28),arrays[1].long()


def indices(y):
    rng = torch.Generator().manual_seed(C['seed'])
    train, val = [], []
    n,k = C['train_per_class'], C['val_per_class']
    for label in IDS:
        idx = torch.where(y==label)[0]
        if len(idx)<n+k:
            raise ValueError('Classe insuffisante')
        idx = idx[torch.randperm(len(idx),generator=rng)]
        train.append(idx[:n])
        val.append(idx[n:n+k])
    return torch.cat(train),torch.cat(val)
