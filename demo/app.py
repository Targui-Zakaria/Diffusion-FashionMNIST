from functools import lru_cache
from time import perf_counter
import gradio as gr
from torchvision.utils import make_grid
from torchvision.transforms.functional import to_pil_image
from src.utils import C,IDS,CK,setup,sync
from src.sampling import load,sample

names = dict(zip(C['names'],IDS))


@lru_cache(maxsize=1)
def runtime():
    device = setup()
    if not (CK/'best_model.pth').exists():
        raise gr.Error("Installer le checkpoint v2 dans checkpoints/ avant la génération.")
    return device,load(device)


def generate(category,method,steps,w,n,seed):
    device,m = runtime()
    steps = C['steps'] if method=='DDPM' else int(steps)
    sync(device)
    start = perf_counter()
    x = sample(m,[names[category]]*int(n),method,steps,w,int(seed))
    sync(device)
    elapsed = perf_counter()-start
    image = to_pil_image(make_grid((x+1)/2,nrow=5,padding=1).cpu())
    return image.resize((image.width*4,image.height*4),0),(
        f'{elapsed:.3f} s · {device.upper()} · {category} × {n}\n'
        f'{method} · {steps} pas · guidage {w} · graine {seed}')


def step_control(method):
    ddpm = method=='DDPM'
    return gr.Slider(minimum=2,maximum=1000,value=1000 if ddpm else 50,
                     step=1,interactive=not ddpm,label='Pas de débruitage')


with gr.Blocks(title='Diffusion • Fashion-MNIST',analytics_enabled=False) as app:
    gr.Markdown('# Atelier de diffusion · Fashion-MNIST\nConservez la graine pour comparer deux réglages sur le même bruit.')
    with gr.Row():
        with gr.Column():
            category = gr.Dropdown(list(names),value='Sac',label='Catégorie')
            method = gr.Radio(['DDIM','DDPM'],value='DDIM',label='Méthode')
            steps = step_control('DDIM')
            method.change(step_control,method,steps)
            w = gr.Slider(0,7,1,step=.5,label='Guidage CFG · 1 = conditionnel simple')
            n = gr.Slider(1,25,5,step=1,label='Images')
            seed = gr.Number(42,minimum=0,maximum=2147483647,precision=0,label='Graine')
            go = gr.Button('Générer',variant='primary')
        with gr.Column():
            gallery = gr.Image(label='Images synthétiques · agrandissement ×4',type='pil')
            info = gr.Textbox(label='Temps et paramètres',interactive=False)
    go.click(generate,[category,method,steps,w,n,seed],[gallery,info],api_name='generate',concurrency_limit=1)

if __name__=='__main__':
    app.launch(share=False)
