#!/usr/bin/env python3
"""Независимые pilot/final seeds; каждая неудача сохраняется, не отбрасывается молча."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(v,'1')
import sys,json,time,argparse,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd
from joblib import Parallel,delayed
from dml_preprint.estimation import *
from dml_preprint.simulation import *

def one(scenario,n,r,stage,kind):
    seed=(202611230+SCENARIOS.index(scenario)*100000+n*100+r if stage=='pilot'
          else (2000000000 if stage=='final' else 3000000000)+SCENARIOS.index(scenario)*10000000+n*1000+r)
    z=generate(n,seed,scenario);x,d,y=z['x'],z['d'],z['y'];rows=[]
    base={'scenario':scenario,'n':n,'rep':r,'seed':seed,'stage':stage,'learner':kind}
    def add(method,contrast,result,truth,target='population',diag=None):
        rows.append({**base,'method':method,'contrast':contrast,'target':target,'truth':truth,**result,**(diag or {}),'error':None})
    for cn,c in CONTRASTS.items():
        truth=.5 if cn=='interaction' else 2.
        phi=signals(y,d,z['mu'],z['p']);add('oracle',cn,average(phi,c),truth)
        means=np.array([y[d==j].mean() for j in range(4)])
        infl=sum(c[j]*(d==j)*(y-means[j])/np.mean(d==j) for j in range(4))
        add('unadjusted',cn,summarize(means@c,infl),truth)
    designs=[('dml',x)]
    if scenario=='collider':designs.append(('collider_adjusted',np.column_stack([x,z['collider']])))
    for method,xx in designs:
        try:
            known=[.25]*4 if scenario in ['randomized','collider'] and method=='dml' else None
            mu,e,fold=crossfit(xx,d,y,kind,known,seed);ph=signals(y,d,mu,e);diag=diagnostics(d,e)
            for cn,c in CONTRASTS.items():
                add(method,cn,average(ph,c),.5 if cn=='interaction' else 2.,diag=diag)
                if scenario in ['randomized','observed_confounding','weak_overlap']:
                    add(method+'_overlap',cn,overlap(y,d,mu,e,c,known is not None),overlap_truth(scenario,cn),target='overlap',diag=diag)
        except Exception as err:
            rows.append({**base,'method':method,'error':repr(err)})
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',default='pilot');ap.add_argument('--reps',type=int,default=50);ap.add_argument('--n',type=int,nargs='+',default=[500]);ap.add_argument('--learner',default='poly');ap.add_argument('--jobs',type=int,default=4);args=ap.parse_args()
    path=ROOT/'output/results'/f'mc_{args.stage}_{args.learner}.csv';path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise SystemExit(f'Не перезаписываем: {path}')
    start=time.perf_counter();jobs=[(s,n,r,args.stage,args.learner) for s in SCENARIOS for n in args.n for r in range(args.reps)]
    result=Parallel(n_jobs=args.jobs,verbose=10)(delayed(one)(*j) for j in jobs)
    df=pd.DataFrame([row for batch in result for row in batch]);df.to_csv(path,index=False)
    (path.with_suffix('.json')).write_text(json.dumps({'args':vars(args),'seconds':time.perf_counter()-start,'jobs':len(jobs),'rows':len(df),'failed_rows':int(df.error.notna().sum())},indent=2))
    print(path, 'seconds',time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
