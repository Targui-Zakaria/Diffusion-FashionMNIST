from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.dataset import raw

if __name__=='__main__':
    for split in (True,False):
        x,y = raw(split)
        print(x.shape,y.bincount())
