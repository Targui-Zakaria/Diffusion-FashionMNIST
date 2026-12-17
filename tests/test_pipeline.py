import pytest
import torch
from src.utils import C,IDS,CK
from src.dataset import raw,indices
from src.preprocessing import datasets,normalize
from src.diffusion import schedule,noisy
from src.ddim import ddim_step,generate_ddim_cfg
from src.ddpm import ddpm_step
from src.unet import UNet
from src.cfg import predict_noise_cfg
from src.sampling import sample,load
from src.evaluate import frechet,scores

torch.set_num_threads(4)


def test_split():
    x,y = raw()
    a,b = indices(y)
    assert x.shape==(60000,1,28,28)
    assert not set(a.tolist()).intersection(b.tolist())
    assert y[a].bincount()[IDS].tolist()==[4000]*5
    assert torch.equal(a,indices(y)[0])


def test_preprocessing():
    assert [len(d) for d in datasets()]==[20000,2500,5000]
    assert normalize(torch.tensor([0,255])).tolist()==[-1,1]


def test_schedule():
    beta,alpha,a = schedule()
    assert len(a)==1000 and (a.diff()<0).all() and torch.allclose(1-beta,alpha)
    assert a[-1]>0


def test_forward_and_reverse():
    x = torch.rand(2,1,28,28)
    e = torch.randn_like(x)
    a = schedule()[2]
    z = noisy(x,torch.tensor([0,0]),e,a)
    one = torch.tensor(1.)
    torch.testing.assert_close(ddim_step(z,e,a[0],one),x)
    torch.testing.assert_close(ddpm_step(z,e,a[0],one,torch.Generator()),x)


def test_unet():
    m = UNet()
    x = torch.rand(2,1,28,28)
    z = m(x,torch.tensor([0,999]),torch.tensor([1,10]))
    assert x.shape==z.shape and torch.isfinite(z).all()
    z.mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())


@pytest.mark.parametrize('w',[0,1,2,3,5,7])
def test_cfg(w):
    def model(x,t,y):
        return y.float()
    y = torch.tensor(IDS)
    torch.testing.assert_close(predict_noise_cfg(model,None,None,y,w),10+w*(y.float()-10))


def test_sampling():
    m = UNet().eval()
    z = generate_ddim_cfg(m,IDS,5,3)
    assert torch.equal(z,generate_ddim_cfg(m,IDS,5,3))
    assert torch.isfinite(z).all() and z.abs().max()<=1
    assert z.shape==(5,1,28,28)
    with pytest.raises(ValueError):
        sample(m,IDS,'DDPM',20)
    with pytest.raises(ValueError):
        sample(m,[10])


def test_checkpoint(tmp_path):
    m = UNet()
    torch.save({'model':m.state_dict()},tmp_path/'best_model.pth')
    other = load('cpu',tmp_path)
    assert all(torch.equal(v,other.state_dict()[k]) for k,v in m.state_dict().items())


def test_metrics():
    x = torch.randn(100,8)
    assert frechet(x,x)<1e-8
    assert frechet(x,x+1)==pytest.approx(8,abs=.001)
    y = torch.tensor(IDS*20)
    assert scores(x,y,x,y)['nearest']<.002


def test_ui(monkeypatch):
    from demo import app
    monkeypatch.setattr(app,'runtime',lambda:('cpu',UNet().eval()))
    image,info = app.generate('Sac','DDIM',4,2,2,42)
    assert image.width>0 and 'DDIM' in info and '42' in info
    assert app.step_control('DDPM').interactive is False


@pytest.mark.skipif(not (CK/'best_model.pth').exists(),reason='Poids v2 absents')
def test_real_generation():
    m = load('cpu')
    z = generate_ddim_cfg(m,IDS)
    assert torch.isfinite(z).all()
    if (CK/'last_model.pth').exists():
        state = torch.load(CK/'last_model.pth',map_location='cpu',weights_only=True)
        assert state['history'] and state['optimizer']['state']
