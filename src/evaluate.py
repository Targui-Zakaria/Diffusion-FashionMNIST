import torch
import pandas as pd
from sklearn.metrics import confusion_matrix
from .utils import IDS,R,C,setup
from .classifier import fit
from .benchmark import CASES,LABELS,name
from .sampling import sample,load


def frechet(x,y):
    """Distance de Fréchet empirique dans les 64 dimensions du CNN."""
    x,y = x.double(),y.double()
    a,b = torch.cov(x.T),torch.cov(y.T)
    val,vec = torch.linalg.eigh(a)
    root = (vec*val.clamp_min(0).sqrt())@vec.T
    cross = torch.linalg.eigvalsh(root@b@root).clamp_min(0).sqrt().sum()
    return ((x.mean(0)-y.mean(0)).square().sum()+a.trace()+b.trace()-2*cross).clamp_min(0).item()


def confusion(y,p,key):
    cm = confusion_matrix(y.numpy(),p.numpy(),labels=IDS)
    pd.DataFrame(cm,index=IDS,columns=IDS).to_csv(R/'metrics'/f'confusion_{key}.csv')
    return (p==y).float().mean().item()


def scores(x,y,ref,labels):
    spread,dist = [],[]
    for i in IDS:
        f = x[y==i]
        spread.append(torch.pdist(f).mean())
        dist.append(torch.cdist(f,ref[labels==i]).amin(1).mean())
    return dict(diversity=torch.stack(spread).mean().item(),nearest=torch.stack(dist).mean().item(),
                fid64=frechet(x,ref))


@torch.no_grad()
def evaluate(device,net,test,batches):
    model = load(device)
    classes = torch.tensor(IDS)

    def embed(x):
        h = net.features(x.to(device))
        return h.cpu(),classes[net.head(h).argmax(1).cpu()]

    x,y = test
    real,p = [torch.cat(t) for t in zip(*(embed(b) for b in x.split(128)))]
    acc = confusion(y,p,'real')
    idx = torch.cat([torch.where(y==i)[0][:500] for i in IDS])
    rest = torch.cat([torch.where(y==i)[0][500:] for i in IDS])
    ref,labels = real[idx],y[idx]
    pd.DataFrame([dict(test_accuracy=acc,**scores(real[rest],y[rest],ref,labels))]).to_csv(
        R/'metrics/real.csv',index=False)
    rows = []
    for case in CASES:
        features,preds = [],[]
        for j in range(batches):
            z = sample(model,LABELS,*case,seed=C['seed']+100+j)
            f,q = embed(z)
            features.append(f)
            preds.append(q)
        target = torch.tensor(LABELS*batches)
        key = name(case)
        row = dict(case=key,n=len(target),accuracy=confusion(target,torch.cat(preds),key),
                   **scores(torch.cat(features),target,ref,labels))
        rows.append(row)
        print(row,flush=True)
        pd.DataFrame(rows).to_csv(R/'metrics/quality.csv',index=False)
    df = pd.read_csv(R/'metrics/speed.csv').merge(pd.DataFrame(rows),on='case')
    if not torch.isfinite(torch.tensor(df[['accuracy','nearest','diversity','fid64']].values)).all():
        raise ArithmeticError('Mesure non finie')
    baseline = pd.read_csv(R/'metrics/real.csv').diversity.iloc[0]
    df['div_gap'] = (df.diversity-baseline).abs()
    df['rank_mean'] = df[['seconds','fid64','nearest','div_gap']].rank().sum(axis=1)
    df['rank_mean'] = (df.rank_mean+2*df.accuracy.rank(ascending=False))/6
    df.sort_values('rank_mean').to_csv(R/'comparisons/final.csv',index=False)


if __name__=='__main__':
    device = setup()
    net,test = fit(device)
    evaluate(device,net,test,C['evaluation_batches'])
