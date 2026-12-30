"""Overlap-weighted native-grid predictions and training-only calibration."""
from m4_train import *
from m4_decide import run
from scipy.spatial import cKDTree
def probpath(mode,f,i):return cache/(key(mode,f)+'_'+name(i)+'.npy')
def marker(mode,f):return out/'training'/('infer_'+key(mode,f)+'.json')

@torch.inference_mode()
def infer(model,case,chunks=8):
    pos=case.coords
    centers=np.unique(pos//24,axis=0)*24+12
    tree=cKDTree(pos)
    col=np.arange(32)-15.5
    w=np.exp(-.5*(col/10.)**2).astype('f')
    n=len(pos)
    total=np.zeros((n,4),'f')
    mass=np.zeros(n,'f')
    for j in range(0,len(centers),chunks):
        centers1=centers[j:j+chunks]
        arr=[np.stack(items) for items in zip(*(case.patch(q) for q in centers1))]
        fine,coarse,_=inputs(arr)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(fine,coarse)
        neighbors=tree.query_ball_point(centers1-.5,r=15.51,p=np.inf)
        ix=np.concatenate(neighbors).astype(int)
        batch=np.repeat(np.arange(len(neighbors)),[len(l) for l in neighbors])
        rel=pos[ix]-centers1[batch]+16
        weight=w[rel].prod(1)
        sub=np.ravel_multi_index((batch,*rel.T),(len(neighbors),32,32,32))
        probs=logits.movedim(1,-1).reshape(-1,4).index_select(0,torch.as_tensor(sub,device='cuda')).float().sigmoid().cpu().numpy()
        np.add.at(total,ix,probs*weight[:,None])
        np.add.at(mass,ix,weight)
    if not np.all(mass>0):raise ValueError('incomplete coverage')
    return total/mass[:,None],len(centers)

def do_fold(mode,f,lane):
    t0=time.monotonic()
    _,cal,test=fitids(f)
    m=Net(mode)
    ck=torch.load(weights(mode,f),map_location='cpu',weights_only=True)
    m.load_state_dict(ck['model'])
    m.to('cuda',memory_format=torch.channels_last_3d).eval()
    log('INFER_BEGIN',mode,f,lane)
    for i in cal+test:
        dest=probpath(mode,f,i)
        if dest.is_file():continue
        start=time.monotonic()
        data=Case(task(f,i),i)
        p,n=infer(m,data)
        if not np.isfinite(p).all():raise ValueError('nonfinite prediction')
        tmp=dest.with_suffix('.part')
        with tmp.open('wb') as fp:np.save(fp,p)
        tmp.replace(dest)
        log('INFER_CASE',mode,f,name(i),n,'tiles','seconds',round(time.monotonic()-start,2))
        del data
    if f=='0':cal=list(range(64))
    def get_pred(i):
        parent=fold[i] if f=='0' and i<64 else f
        return task(f,i),np.load(probpath(mode,parent,i))
    run(mode,f,cal,test,get_pred)
    js(marker(mode,f),dict(mode=mode,fold=f,test=test,seconds=time.monotonic()-t0))
    log('INFER_DONE',mode,f,lane,round(time.monotonic()-t0,2))

def main(lane):
    torch.set_num_threads(1)
    jobs=[(m,f) for m in ('B','A','B0') for f in '1234']
    while True:
        remaining=[(m,f) for m,f in jobs if not marker(m,f).exists()]
        if not remaining:return
        for mode,f in remaining:
            if not trained(mode,f).exists():continue
            with claim('m4_infer_'+key(mode,f)) as ok:
                if not ok or marker(mode,f).exists():continue
                do_fold(mode,f,lane)
                torch.cuda.empty_cache()
                break
        else:time.sleep(10)

if __name__=='__main__':main(int(sys.argv[1]))
