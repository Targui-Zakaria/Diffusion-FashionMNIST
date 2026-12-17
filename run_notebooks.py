"""Exécuter les carnets avec le Python actif et conserver leurs sorties."""
import sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

root = Path(__file__).resolve().parent
for arg in sys.argv[1:] or range(1,11):
    path = next((root/'notebooks').glob(f'{int(arg):02}_*.ipynb'))
    nb = nbformat.read(path,4)
    km = KernelManager(kernel_name='python3')
    km.kernel_spec.argv[0] = sys.executable
    client = NotebookClient(nb,km=km,timeout=3600,resources={'metadata':{'path':str(root)}})
    try:
        client.execute()
        nbformat.validate(nb)
        nbformat.write(nb,path)
        print(path.name,'OK',flush=True)
        with (root/'PROJECT_STATUS.md').open('a',encoding='utf8') as f:
            f.write(f'\n{path.name} exécuté et validé.\n')
    finally:
        if km.has_kernel:
            km.shutdown_kernel(now=True)
