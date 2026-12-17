import math
import torch
from torch import nn
from torch.nn import functional as F
from .utils import C


class Block(nn.Module):
    def __init__(self,a,b):
        super().__init__()
        self.first = nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(8,b),nn.SiLU())
        self.modulate = nn.Sequential(nn.SiLU(),nn.Linear(128,2*b))
        self.second = nn.Sequential(nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(8,b))
        self.skip = nn.Conv2d(a,b,1)

    def forward(self,x,e):
        gain,bias = self.modulate(e)[:,:,None,None].chunk(2,1)
        h = self.second(self.first(x))
        return F.silu(self.skip(x)+h*(1+gain)+bias)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('freq',torch.exp(-math.log(10000)*torch.arange(64)/63))
        self.time = nn.Sequential(nn.Linear(128,128),nn.SiLU(),nn.Linear(128,128))
        self.label = nn.Embedding(C['null_class']+1,128)
        self.down = Block(1,32)
        self.deep = Block(32,64)
        self.center = Block(64,128)
        self.up = nn.ConvTranspose2d(128,64,2,2)
        self.decode = Block(128,64)
        self.last = nn.ConvTranspose2d(64,32,2,2)
        self.finish = Block(64,32)
        self.out = nn.Conv2d(32,1,1)

    def forward(self,x,t,y):
        phase = t[:,None]*self.freq
        e = self.time(torch.cat([phase.sin(),phase.cos()],1))+self.label(y)
        a = self.down(x,e)
        b = self.deep(F.avg_pool2d(a,2),e)
        c = self.center(F.avg_pool2d(b,2),e)
        d = self.decode(torch.cat([self.up(c),b],1),e)
        return self.out(self.finish(torch.cat([self.last(d),a],1),e))
