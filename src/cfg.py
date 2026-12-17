import torch
from .utils import C


def predict_noise_cfg(model,x,t,y,w):
    cond = model(x,t,y)
    if w==1:
        return cond
    null = model(x,t,torch.full_like(y,C['null_class']))
    return null+w*(cond-null)
