import argparse
import time
import pandas as pd
import torch
from torch.nn import functional as F
from .unet import UNet
from .preprocessing import loaders
from .diffusion import schedule,noisy
from .utils import C,CK,R,save,setup,sync


def train(smoke=True,resume=False,epochs=None):
    device = setup()
    if not smoke and device!='cuda':
        raise RuntimeError("Entraînement complet réservé à CUDA")
    folder = CK/'smoke' if smoke else CK
    folder.mkdir(exist_ok=True)
    last = folder/'last_model.pth'
    if not smoke and last.exists() and not resume:
        raise FileExistsError("Utiliser --resume pour continuer")
    m = UNet().to(device)
    opt = torch.optim.AdamW(m.parameters(),lr=C['lr'])
    history = []
    if resume:
        state = torch.load(last,map_location='cpu',weights_only=True)
        if state['config']!=C:
            raise ValueError('Configuration incompatible')
        m.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        history = state['history']
    abar = schedule(device)[2]
    tr,va,_ = loaders()
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(len(history),epochs or (1 if smoke else C['epochs'])):
        start = time.perf_counter()
        tr.generator.manual_seed(C['seed']+epoch)
        row = {'epoch':epoch+1}
        for training,loader in [(True,tr),(False,va)]:
            m.train(training)
            gen = torch.Generator(device=device).manual_seed(10000+epoch if training else 123)
            total = torch.zeros((),device=device)
            count = 0
            for i,(x,y) in enumerate(loader):
                if smoke and i>=2:
                    break
                x,y = x.to(device),y.to(device)
                t = torch.randint(C['steps'],y.shape,generator=gen,device=device)
                eps = torch.randn(x.shape,generator=gen,device=device)
                if training:
                    y = y.masked_fill(torch.rand(y.shape,device=device,generator=gen)<C['dropout'],C['null_class'])
                with torch.set_grad_enabled(training):
                    loss = F.mse_loss(m(noisy(x,t,eps,abar),t,y),eps)
                    if training:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                total += loss.detach()*len(x)
                count += len(x)
            if not torch.isfinite(total):
                raise ArithmeticError('Perte non finie')
            row['train' if training else 'val'] = total.item()/count
        sync(device)
        row.update(seconds=time.perf_counter()-start,device=device,
                   peak_MiB=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None)
        if row['val']<min((r['val'] for r in history),default=float('inf')):
            save({'model':m.state_dict(),'epoch':epoch+1,'config':C},folder/'best_model.pth')
        history.append(row)
        save(dict(model=m.state_dict(),optimizer=opt.state_dict(),history=history,config=C),last)
        print(row,flush=True)
        prefix = 'smoke_' if smoke else ''
        df = pd.DataFrame(history)
        df.to_csv(R/'metrics'/f'{prefix}training_history.csv',index=False)
        from matplotlib.figure import Figure
        fig = Figure()
        ax = fig.subplots()
        ax.plot(df.epoch,df.train,'o-',label='Apprentissage')
        ax.plot(df.epoch,df.val,'o-',label='Validation')
        ax.set(xlabel='Époque',ylabel='MSE')
        ax.legend()
        fig.savefig(R/'figures'/f'{prefix}training_loss.png')
    return history


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    p.add_argument('--resume',action='store_true')
    args = p.parse_args()
    train(not args.full,args.resume)
