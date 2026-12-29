import os
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from plan22 import SPLIT, SHARED, DATA

root=Path(os.environ['K4'])
out=Path(os.environ['OUT'])
cache=Path(os.environ['CACHE'])
train=list(SPLIT['train'])
val=list(SPLIT['val'])
assert len(train)==64 and len(val)==16 and len(SPLIT['test'])==20 and len(set(train+val+list(SPLIT['test'])))==100
def name(i):
    return ('T%02d'%(i+1)) if i<64 else ('V%02d'%(i-63))
def paths(i):
    if not 0<=i<80: raise IndexError(i)
    key=(train+val)[i]
    f=key+'.nii.gz'
    if i<64:
        return {n:cache/k/f for n,k in [('v','v90k'),('ct','ct'),('gt','gt'),('h','h3_02000'),('j','j3_02000')]}
    return dict(ct=Path(os.environ['VA'])/(key+'_0000.nii.gz'),gt=SHARED/'raw'/DATA.name/'labelsVa'/f,
        v=out/'K2/validation_00000/masks'/f,k=out/'K2/validation_06000/masks'/f,p=out/'K3/validation_10000/masks'/f,
        h=Path(os.environ['H3_VAL_MASKS'])/f,
        j=Path(os.environ['J3_VAL_MASKS'])/f)

def image(path,ref=None,ct=False):
    im=sitk.ReadImage(str(path))
    grid=(im.GetSize(),im.GetSpacing(),im.GetOrigin(),im.GetDirection())
    if ref is not None and not all(np.allclose(a,b,atol=1e-5,rtol=0) for a,b in zip(grid,ref)):
        raise ValueError('native image grids differ')
    a=sitk.GetArrayFromImage(im)
    if not ct:
        if a.max()!=1 or a.min()!=0: raise ValueError('expected a nonempty binary mask')
        a=a.astype(bool,copy=False)
    return a,grid
def save_np(path,**items):
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as fp:np.savez_compressed(fp,**items)
    tmp.replace(path)
def load_np(path):
    with np.load(path,allow_pickle=False) as f:return dict(f)
