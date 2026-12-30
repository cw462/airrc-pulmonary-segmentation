"""Native HU cache cropped to the predicted field plus context. Distance channels on a 4-voxel lattice."""
from m4_data import *
from k4_risk import _surface
from scipy.ndimage import distance_transform_edt

def ctpath(i):return cache/'raw'/(name(i)+'_ct.npy')
def distpath(tag,i):return cache/'feat'/('D'+tag+'_'+name(i)+'.npy')
def corner(shape,v):
    c=xyz(v,shape)
    return np.maximum(0,c.min(0)-56),np.minimum(shape,c.max(0)+57)
def save(path,array):
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as f:np.save(f,array,allow_pickle=False)
    tmp.replace(path)

def build(i):
    while not raw(i).exists():time.sleep(3)
    d=load_np(raw(i))
    shape=d['shape']
    lo,hi=corner(shape,d['v'])
    if not ctpath(i).exists():
        ct,_=image(paths(i)['ct'],ct=True)
        ct=ct[tuple(map(slice,lo,hi))]
        save(ctpath(i),np.rint(np.clip(ct,-1000,1100)).astype(np.int16))
        del ct
    tags=sorted(set(task(f,i) for f in ('1234' if i<64 else '0')))
    for tag in tags:
        if distpath(tag,i).is_file():continue
        while not poolfile(tag,i).is_file():time.sleep(2)
        with np.load(poolfile(tag,i)) as z:
            fg=z['fg']
            volume=np.zeros(tuple(shape),bool)
            volume.ravel()[fg]=True
            sources=(_surface(volume),z['bs'],z['extra'])
        grid=(shape+3)//4
        fields=[]
        for src in sources:
            valid=np.ones(grid,bool)
            valid[tuple((xyz(src,shape)//4).T)]=False
            a=distance_transform_edt(valid,sampling=d['sp']*4) if len(src) else np.full(grid,8.)
            fields.append(np.rint(a.clip(0,8)*30).astype(np.uint8))
        save(distpath(tag,i),np.stack(fields,0))
    log('DATA_READY',name(i),tags)

if __name__=='__main__':
    ids=sorted(range(64),key=lambda i:(fold[i]=='1',i))+list(range(64,80))
    with ProcessPoolExecutor(4) as pool:list(pool.map(build,ids))
    log('DATA_ALL_DONE')
