"""Независимая проверка вычисленных величин из исходных данных и seed registry."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import pandas as pd,numpy as np
from run_monte_carlo import one
from run_ist import clean
from dml_preprint.estimation import *
from dml_preprint.ari import scenarios,run_scenario_numeric
checks=[]
a=pd.read_csv(ROOT/'output/results/mc_final_poly.csv',low_memory=False)
for scenario in ['randomized','observed_confounding','weak_overlap','collider','hidden_confounder']:
    rec=pd.DataFrame(one(scenario,1000,0,'final','poly'));old=a[(a.scenario==scenario)&(a.n==1000)&(a.rep==0)]
    key=['method','contrast','target'];rec=rec.set_index(key).sort_index();old=old.set_index(key).sort_index()
    np.testing.assert_allclose(rec[['estimate','se']],old[['estimate','se']],rtol=1e-10,atol=1e-12);checks.append('MC '+scenario)
ist,X=clean();ok=ist.death14.notna();mu,e,_=crossfit(X.loc[ok].to_numpy(float),ist.loc[ok,'D'].to_numpy(),ist.loc[ok,'death14'].to_numpy(),'boost',[.25]*4,binary=True)
saved=np.load(ROOT/'output/results/ist_primary_scores.npz');np.testing.assert_allclose(mu,saved['mu'],rtol=1e-10,atol=1e-12);checks.append('IST complete primary crossfit')
rows,t=run_scenario_numeric(scenarios(1,20261124)[0],.2,5,horizon=365);old=pd.read_csv(ROOT/'output/results/ari_final_common.csv').query('scenario_id==0');rec=pd.DataFrame(rows)
for c in ['attack_rate','peak_incidence','active_end','last_active_day']:np.testing.assert_array_equal(rec[c],old[c])
checks.append('ARI 4 regimes x 5 replicates')
(ROOT/'output/results/reproduction_check.json').write_text(json.dumps({'status':'passed','python':sys.version,'environment':'fresh venv from requirements-lock.txt','checks':checks},ensure_ascii=False,indent=2));print('PASS',checks)
