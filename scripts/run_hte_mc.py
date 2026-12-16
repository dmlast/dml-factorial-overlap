import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd
from joblib import Parallel,delayed
from dml_preprint.estimation import *
from dml_preprint.simulation import *

def one(s,r):
    seed=3300000+10000*(['randomized','observed_confounding','weak_overlap','constant'].index(s))+r
    z=generate(2000,seed,'randomized' if s=='constant' else s)
    if s=='constant':z['y']-=(z['d']==3)*(z['tau']-.5)
    try:
        h,a=honest_hte(z['x'],z['d'],z['y'],'poly',[.25]*4 if s in ['randomized','constant'] else None,seed)
        if h['status']!='ok':return [{'scenario':s,'rep':r,'error':h['status']}]
        ref=generate(20000,seed+999999,'randomized');sr=a['proxy_model'].predict(ref['x']);tr=np.full(20000,.5) if s=='constant' else ref['tau'];truth=heterogeneity(tr,sr,a['cuts'])
        rows=[]
        for name in ['blp','gap']:
            q=h[name];t=truth[name]['estimate'];rows.append({'scenario':s,'rep':r,'parameter':name,'truth':t,**q,'covered':q['lo']<=t<=q['hi'],'holm_reject':h['holm_p_'+name]<.05,'error':None})
        for j,q in enumerate(h['gates']):
            t=truth['gates'][j]['estimate'];rows.append({'scenario':s,'rep':r,'parameter':f'g{j+1}','truth':t,**q,'covered':q['lo']<=t<=q['hi'],'error':None})
        return rows
    except Exception as err:return [{'scenario':s,'rep':r,'error':repr(err)}]
if __name__=='__main__':
    out=ROOT/'output/results/hte_mc.csv'
    if out.exists():raise SystemExit('Refuse overwrite')
    result=Parallel(n_jobs=4,verbose=10)(delayed(one)(s,r) for s in ['randomized','observed_confounding','weak_overlap','constant'] for r in range(100))
    pd.DataFrame([row for batch in result for row in batch]).to_csv(out,index=False)
