"""Run the real supervisor with two isolated synthetic CPU child processes.
Only temporary synthetic val_v2 and NIfTI are used. No access to any real data.
"""
import json
from types import SimpleNamespace
import run as launcher
import numpy as np,SimpleITK as s,tempfile,os
import PARSE2022_ZeroTrain_Audit as au
from scipy.ndimage import distance_transform_edt
from pathlib import Path
rng=np.random.default_rng(49)
for _ in range(18):
 q=rng.random((8,9,10))>.45
 sp=rng.uniform(.45,2.4,3)
 dt=np.where(q,distance_transform_edt(q,sampling=sp),distance_transform_edt(~q,sampling=sp))
 idx=np.flatnonzero(np.ones(q.shape))
 assert np.array_equal((dt<=1.6).ravel(),au.near(q,idx,sp))
 u=rng.random(q.shape)>.6;v=rng.random(q.shape)>.61
 au.transitions(q,v,u,sp)
print('physical partitions and exact dice decomposition OK')
with tempfile.TemporaryDirectory() as d:
 z=Path(d)/'previous';z.mkdir(); gt=z/'gt';gt.mkdir();ss=z/'source';ss.mkdir()
 (ss/'val_v2.py').write_text(f"from pathlib import Path\nSPLIT=dict(train=[],test=[],val={list(au.CODES)})\nVAL=SPLIT['val']\nLABELS=Path({str(gt)!r})\n")
 y=np.zeros((20,10,10),np.uint8);y[:10]=1
 v=y.copy();v.ravel()[877:1000]=0;v.ravel()[1000:1123]=1
 for m in range(850,880):
  for p in range(970,1030):
   if abs(200*m/(1000+p)-87.67271588)<.004:break
  else: continue
  break
 v=y.copy();v.ravel()[m:1000]=0;v.ravel()[1000:1000+p-m]=1
 a=v.copy();a.ravel()[m:1000]=1
 b=v.copy();b.ravel()[1000:1000+p-m]=0
 def save(x,folder):
  folder.mkdir(exist_ok=True,parents=True)
  im=s.GetImageFromArray(x);im.SetSpacing([.8,.82,1.2])
  first=folder/'V01.nii.gz'
  s.WriteImage(im,str(first))
  for k in au.CODES[1:]:os.link(first,folder/(k+'.nii.gz'))
 save(y,gt)
 for arm in au.ARMS:
  for step in (0,)+au.COMMON+(au.EXTRA if arm=="F2plus" else ()):
   r=z/arm
   u=v if not step else (a if arm=='F2plus' else b)
   save(u,r/('validation_%05d'%step)/'masks')
   au.writecsv(r/('val_%05d.csv'%step),[dict(case=c,dice=200.*np.count_nonzero(u&y)/(int(u.sum()+y.sum()))) for c in au.CODES])
 job=Path(d)/'job'
 job.mkdir()
 cfg=SimpleNamespace(mode='smoke',out=job,src=ss,previous=z,site=None,gpu='auto',audit_only=False)
 lock=os.open(job,os.O_RDONLY|os.O_DIRECTORY)
 try:
  launcher.supervise(cfg,lock)
  tasks=json.loads((job/'tasks.json').read_text())
  assert set(tasks)=={'audit','H1'} and all(t['state']=='complete' for t in tasks.values())
  md=(job/tasks['audit']['report']).read_text(encoding='utf-8')
  assert md.count('100.00000')==3
  assert '合成演练' in (job/tasks['H1']['report']).read_text(encoding='utf-8')
  cfg.audit_only=True
  launcher.supervise(cfg,lock)
  assert json.loads((job/'tasks.json').read_text())['audit']['state']=='already_complete'
 finally:
  os.close(lock)
 print('PASS parallel synthetic H1, original-grid audit and skipping a finished audit')
