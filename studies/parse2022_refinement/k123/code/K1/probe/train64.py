"""Cross-fit a CPU selector on training patients using the original PARSE metrics.
This script never runs inference or opens validation or test images.
"""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
from probe import extract, train_targets, fit_predict, actions, apply, folds, need


def train_ids(split):
    a, b, c = [list(split[k]) for k in ('train', 'val', 'test')]
    need(list(map(len, (a,b,c))) == [64,16,20] and len(set(a+b+c)) == 100, 'split')
    need(all(isinstance(k,str) and k and Path(k).name == k and k not in ('.','..')
             for k in a), 'Bad train case id')
    return a


def read_case(folder, key, keys):
    import SimpleITK as sitk
    need(key in keys, 'train only')
    geo = None
    out = []
    for name in ('v90k', 'h3_02000', 'j3_02000', 'gt'):
        p = folder/name/(key+'.nii.gz')
        im = sitk.ReadImage(str(p))
        current = (im.GetSize(), im.GetOrigin(), im.GetDirection(), im.GetSpacing())
        need(im.GetDimension()==3 and im.GetNumberOfComponentsPerPixel()==1, 'scalar 3D only')
        if geo is None:
            geo = current
        need(all(np.allclose(a,b,atol=1e-5,rtol=0) for a,b in zip(geo,current)), 'grid mismatch')
        z = sitk.GetArrayViewFromImage(im)
        need(np.any(z) and all(((a==0)|(a==1)).all() for a in z), 'expected binary nonempty')
        out.append(z.astype(bool))
        del z, im
    return (*out, geo)


def read_ct(folder, key, keys, geo):
    import SimpleITK as sitk
    need(key in keys, 'train only')
    im = sitk.ReadImage(str(folder/'ct'/(key+'.nii.gz')))
    current = (im.GetSize(), im.GetOrigin(), im.GetDirection(), im.GetSpacing())
    need(im.GetDimension()==3 and im.GetNumberOfComponentsPerPixel()==1 and
         all(np.allclose(a,b,atol=1e-5,rtol=0) for a,b in zip(geo,current)), 'CT geometry')
    return sitk.GetArrayFromImage(im)


def reference(site, y, geo):
    # Do not use the validation-only _reference() or change its guard.
    return site.extract_reference_branches(site.skeleton_coordinates(y), geo[3], geo[2])


def score(site, graph, y, mask, spacing):
    need(mask.any(), 'empty prediction')
    b, rows = site.branch_coverages(graph, mask)
    rows = [r for r in rows if not r['exclusion_reason']]
    hits = np.array([r['detected80'] for r in rows],bool)
    bdr = 100.*b['branch_detection_rate_80']
    need(len(hits)>0 and abs(hits.mean()*100-bdr)<1e-6,'branch mismatch')
    hd = float(site._hd95(y, mask, spacing))
    need(np.isfinite(hd),'nonfinite HD')
    stats = dict(dice=200.*np.count_nonzero(y&mask)/(y.sum()+mask.sum()),bdr80=bdr,hd95=hd)
    return stats, hits, [r['branch_id'] for r in rows]


def evaluate(site, graph, v, y, spacing, c, pred, index, fold):
    rows=[]
    for name, take in actions(c,pred,2026+index).items():
        mask = apply(v,c,take)
        stats, hits, ids = score(site,graph,y,mask,spacing)
        if name == 'V90k':
            base, old, reference_ids = stats,hits,ids
        need(ids==reference_ids,'branch order changed')
        if name == 'add_only':
            need(not (old & ~hits).any() and not (v&~mask).any(),'unexpected branch loss')
        i = c.idx[take[c.group]]
        pos = mask.ravel()[i]
        label = y.ravel()[i]
        rows.append(dict(patient=f'T{index+1:02d}',fold=fold,policy=name,**stats,
                    **{'d_'+k:stats[k]-base[k] for k in base},
                    gained=int((hits&~old).sum()), lost=int((old&~hits).sum()),
                    fix_fn=int((pos&label).sum()), new_fp=int((pos&~label).sum()),
                    fix_fp=int((~pos&~label).sum()), new_fn=int((~pos&label).sum()),
                    actions=int(take.sum())))
    return rows


def save(path, rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    out=[]
    for name in dict.fromkeys(r['policy'] for r in rows):
        rs=[r for r in rows if r['policy']==name]
        need(len(rs)==len(set(r['patient'] for r in rs))==64,'incomplete training predictions')
        r=dict(policy=name,n=len(rs))
        for k in ('dice','bdr80','hd95','d_dice','d_bdr80','d_hd95'):
            a=np.array([e[k] for e in rs])
            r[k]=float(a.mean())
            if k.startswith('d_'):
                r[k+'_wins']=int(((a<0) if k=='d_hd95' else (a>0)).sum())
        for k in ('gained','lost','fix_fn','new_fp','fix_fp','new_fn','actions'):
            r[k]=sum(e[k] for e in rs)
        out.append(r)
    return out


def run(args):
    folder, src, site_dir, out = [p.resolve() for p in (args.cache,args.src,args.site_dir,args.out)]
    need(not out.exists() and all(r!=out and r not in out.parents for r in [folder,src,site_dir]),
         'choose new output outside the cache and code')
    sys.path[:0]=[str(site_dir),str(src)]
    import site_local as site
    import plan22
    need(Path(site.__file__).resolve()==site_dir/'site_local.py' and
         Path(plan22.__file__).resolve()==src/'plan22.py','wrong local modules')
    keys=train_ids(plan22.SPLIT)
    if args.f3:
        from krun.cache import check_ready,read_json
        from types import SimpleNamespace
        check_ready(SimpleNamespace(v=plan22,train=keys,teacher_cache=folder,
                                   vsha=read_json(args.f3)['source_sha256']))
    elif len(keys)!=64 or (folder/'EXPORT_READY.json').exists():
        raise ValueError('Pass --f3 when reading a sealed K1 cache')
    tables=[]
    for i, key in enumerate(keys):
        print(f'Features T{i+1:02d}',flush=True)
        v,h,j,y,geo=read_case(folder,key,keys)
        spacing=np.asarray(geo[3][::-1])
        ct=read_ct(folder,key,keys,geo)
        c=extract(ct,v,h,j,spacing)
        del ct,h,j
        graph=reference(site,y,geo)
        centers=np.ravel_multi_index(np.asarray(graph['coords_zyx']).T,y.shape)
        tables.append((c,train_targets(c,v,y,spacing,centers)))
        del v,y,graph
    rows=[]
    for f, split in enumerate(folds(64),1):
        train=[tbl for i,tbl in enumerate(tables) if i not in split]
        held=[tables[i][0] for i in split]
        need(len(train)==48 and len(held)==16,'wrong fold')
        predictions=fit_predict(train,held)
        for i,c,pred in zip(split,held,predictions):
            i=int(i)
            print(f'Fold {f} score T{i+1:02d}',flush=True)
            v,h,j,y,geo=read_case(folder,keys[i],keys)
            del h,j
            graph=reference(site,y,geo)
            rows.extend(evaluate(site,graph,v,y,np.asarray(geo[3][::-1]),c,pred,i,f))
            del v,y,graph
    summary=summarize(rows)
    out.mkdir(parents=True)
    save(out/'train64_patients.csv',rows)
    save(out/'train64_summary.csv',summary)
    (out/'NOTICE.txt').write_text('Selector-only cross-fitting on training data. Upstream models saw training patients. Not validation or test scores. Three frozen predictions required.\n',encoding='utf-8')
    for r in summary:
        print(r['policy'],*(round(r[k],5) for k in ('d_dice','d_bdr80','d_hd95')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('src','site-dir','cache','out'):
        parser.add_argument('--'+k,required=True,type=Path)
    parser.add_argument('--f3',type=Path)
    run(parser.parse_args())
