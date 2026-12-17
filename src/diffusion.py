import torch
from .utils import C


def schedule(device='cpu'):
    beta = torch.linspace(C['beta_start'],C['beta_end'],C['steps'],device=device)
    alpha = 1-beta
    return beta,alpha,alpha.cumprod(0)


def noisy(x,t,eps,abar):
    a = abar[t,None,None,None]
    return a.sqrt()*x+(1-a).sqrt()*eps
