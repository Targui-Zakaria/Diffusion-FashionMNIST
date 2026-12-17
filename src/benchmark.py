import time
import platform
import psutil
import torch
import pandas as pd
from torchvision.utils import save_image
from .utils import C,R,IDS,setup,sync
from .sampling import load,sample

LABELS = [i for i in IDS for _ in range(5)]
CASES = [('DDPM',1000,1)]+[('DDIM',n,1) for n in (100,50,25,10)]+[('DDIM',50,w) for w in (2,3,5,7)]


def name(case):
    return '%s_%d_w%d'%case


def run():
    device = setup()
    m = load(device)
    gpu = device=='cuda'
    rows = []
    for case in CASES:
        key = name(case)
        sample(m,LABELS,*case,seed=1)
        for i in range(C['repeats']):
            sync(device)
            if gpu:
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            x = sample(m,LABELS,*case,seed=C['seed']+i)
            sync(device)
            seconds = time.perf_counter()-start
            rows.append(dict(case=key,seed=C['seed']+i,seconds=seconds,
                             peak_cuda_MiB=torch.cuda.max_memory_allocated()/2**20 if gpu else None,
                             rss_end_MiB=psutil.Process().memory_info().rss/2**20,
                             hardware=torch.cuda.get_device_name() if gpu else platform.processor()))
            if i==0:
                save_image((x+1)/2,R/'generated_images'/f'{key}.png',nrow=5,padding=1)
            del x
        print(key,seconds,flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(R/'metrics/timings.csv',index=False)
    df = raw.groupby('case',sort=False).agg(seconds=('seconds','mean'),std_s=('seconds','std'),
            peak_cuda_MiB=('peak_cuda_MiB','max'),rss_end_MiB=('rss_end_MiB','mean'))
    df['s_image'] = df.seconds/len(LABELS)
    df['images_s'] = 1/df.s_image
    df['speedup'] = df.seconds.iloc[0]/df.seconds
    df['time_saved_pct'] = 100*(1-1/df.speedup)
    df['step_reduction_pct'] = [100*(1-n/1000) for _,n,_ in CASES]
    df.to_csv(R/'metrics/speed.csv')
    return df


if __name__=='__main__':
    print(run())
