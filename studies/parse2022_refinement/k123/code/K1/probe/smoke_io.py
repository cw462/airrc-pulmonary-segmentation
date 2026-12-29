"""Synthetic integration check. Dummy metrics here are not benchmark results."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess,sys,csv
import SimpleITK as sitk
import numpy as np


def run():
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        src,cache,output=root/'src',root/'cache',root/'results'
        src.mkdir()
        (src/'plan22.py').write_text(
            'SPLIT=dict(train=[str(i) for i in range(64)],val=[str(i) for i in range(64,80)],test=[str(i) for i in range(80,100)])\n')
        (src/'site_local.py').write_text('''import numpy as np
def skeleton_coordinates(y):return np.argwhere(y)[::10]
def extract_reference_branches(x,s,d):return dict(coords_zyx=x)
def branch_coverages(graph,m):
    h=m[tuple(graph['coords_zyx'].T)]
    return dict(branch_detection_rate_80=h.mean()),[dict(exclusion_reason='',detected80=x,branch_id=i) for i,x in enumerate(h)]
def _hd95(y,m,s):return 0.
''')
        rng=np.random.default_rng(2026)
        for i in range(64):
            ct=rng.integers(-800,401,(12,10,12),dtype=np.int16)
            gt=ct>100
            v=gt^(rng.random(gt.shape)<.1)
            for k,a in dict(ct=ct,v90k=v,gt=gt,h3_02000=v&(rng.random(gt.shape)>.1),
                            j3_02000=v|(rng.random(gt.shape)<.05)).items():
                (cache/k).mkdir(exist_ok=True,parents=True)
                image=sitk.GetImageFromArray(a.astype(np.int16))
                image.SetSpacing((.7,.8,1.6))
                sitk.WriteImage(image,str(cache/k/f'{i}.nii.gz'))
        cmd=[sys.executable,'-B',str(Path(__file__).resolve().with_name('train64.py')),
             '--cache',str(cache),'--src',str(src),'--site-dir',str(src),'--out',str(output)]
        subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
        with (output/'train64_patients.csv').open(encoding='utf-8-sig') as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==7*64 and len(set(r['patient'] for r in rows))==64
        assert all(r['lost']=='0' for r in rows if r['policy']=='add_only')
        assert all(r['d_dice']=='0.0' for r in rows if r['policy']=='V90k')
        print("Synthetic NIfTI integration passed. Dummy branch and HD interfaces only.")


if __name__=='__main__':run()
