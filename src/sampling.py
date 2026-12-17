import torch
from .unet import UNet
from .utils import IDS,C,CK
from .diffusion import schedule
from .cfg import predict_noise_cfg
from .ddpm import ddpm_step
from .ddim import ddim_step


def load(device,folder=CK):
    state = torch.load(folder/'best_model.pth',map_location='cpu',weights_only=True)
    model = UNet()
    model.load_state_dict(state['model'])
    return model.to(device).eval()


@torch.inference_mode()
def sample(model,labels,method='DDPM',steps=1000,w=1,seed=42):
    if method not in ('DDPM','DDIM') or not 2<=steps<=C['steps']:
        raise ValueError('Méthode ou pas incompatibles')
    if method=='DDPM' and steps!=C['steps']:
        raise ValueError('DDPM exige tous les pas')
    if not 1<=len(labels)<=64 or not set(labels)<=set(IDS):
        raise ValueError('Lot incorrect')
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    y = torch.tensor(labels,device=device)
    x = torch.randn(len(y),1,28,28,generator=rng,device=device)
    abar = schedule(device)[2]
    times = torch.linspace(C['steps']-1,0,steps).round().long().tolist()
    for i,j in zip(times,times[1:]+[-1]):
        eps = predict_noise_cfg(model,x,torch.full_like(y,i),y,w)
        a,b = abar[i],abar[j] if j>=0 else abar.new_tensor(1.)
        x = ddpm_step(x,eps,a,b,rng) if method=='DDPM' else ddim_step(x,eps,a,b)
    if not torch.isfinite(x).all():
        raise ArithmeticError('Sortie non finie')
    return x.clamp(-1,1)
