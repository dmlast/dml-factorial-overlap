#!/usr/bin/env python3
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,json,time,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from dml_preprint.ari import scenarios,run_scenario,run_scenario_numeric
import pandas as pd
from joblib import Parallel,delayed

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',default='pilot');ap.add_argument('--n',type=int,default=20);ap.add_argument('--reps',type=int,default=3);ap.add_argument('--increment',type=float,nargs='+',default=[.1,.2,.3]);ap.add_argument('--coupling',default='common');ap.add_argument('--jobs',type=int,default=4);ap.add_argument('--horizon',type=int,default=180);ap.add_argument('--backend',choices=['upstream','numeric'],default='numeric');a=ap.parse_args()
    out=ROOT/'output/results'/f'ari_{a.stage}_{a.coupling}.csv'
    if out.exists():raise SystemExit('Refuse overwrite '+str(out))
    ss=scenarios(a.n,20261123 if a.stage.startswith('pilot') else 20261124)
    start=time.perf_counter();jobs=[(s,inc,a.reps,a.coupling) for s in ss for inc in a.increment]
    results=Parallel(n_jobs=a.jobs,verbose=10)(delayed(run_scenario_numeric)(*j,a.horizon) if a.backend=='numeric' else delayed(run_scenario)(*j) for j in jobs)
    df=pd.DataFrame([row for batch,_ in results for row in batch]);df.to_csv(out,index=False)
    out.with_suffix('.json').write_text(json.dumps({'args':vars(a),'seconds':time.perf_counter()-start,'sum_worker_seconds':sum(t for _,t in results),'max_active_end':int(df.get('active_end',df.active_day180).max()),'runs':len(df)},indent=2));print(out,flush=True)
if __name__=='__main__':main()
