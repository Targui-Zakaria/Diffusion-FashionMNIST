import torch
from torch import nn
from .utils import IDS,CK,save
from .preprocessing import datasets


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1,16,3),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),
            nn.Linear(800,64),nn.ReLU())
        self.head = nn.Linear(64,len(IDS))

    def forward(self,x):
        return self.head(self.features(x))


def fit(device):
    model = CNN().to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    train,_,test = datasets()
    x,y = train.tensors
    labels = torch.tensor(IDS)
    targets = torch.searchsorted(labels,y)
    for _ in range(4):
        for idx in torch.randperm(len(y)).split(128):
            loss = nn.functional.cross_entropy(model(x[idx].to(device)),targets[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    save(model.state_dict(),CK/'classifier.pth')
    return model.eval(),test.tensors
