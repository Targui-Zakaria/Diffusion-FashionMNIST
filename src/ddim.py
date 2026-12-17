def ddim_step(x,eps,a,b):
    clean = ((x-(1-a).sqrt()*eps)/a.sqrt()).clamp(-1,1)
    return b.sqrt()*clean+(1-b).sqrt()*eps


def generate_ddim_cfg(model,labels,steps=50,guidance_scale=3,seed=42):
    from .sampling import sample
    return sample(model,labels,'DDIM',steps,guidance_scale,seed)
