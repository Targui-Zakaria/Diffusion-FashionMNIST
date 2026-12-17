import torch


def ddpm_step(x,eps,a,b,rng):
    alpha = a/b
    mean = (x-(1-alpha)*eps/(1-a).sqrt())/alpha.sqrt()
    var = (1-alpha)*(1-b)/(1-a)
    return mean+var.sqrt()*torch.randn(x.shape,generator=rng,device=x.device)
