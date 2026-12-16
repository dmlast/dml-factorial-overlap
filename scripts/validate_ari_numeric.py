import sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from dml_preprint.ari import scenarios,run_scenario,run_scenario_numeric
import pandas as pd
if __name__=='__main__':
    s=scenarios(1,20261124)[0];reference,_=run_scenario(s,.2,1);a=pd.DataFrame(reference);start=time.perf_counter();rows,t=run_scenario_numeric(s,.2,1);b=pd.DataFrame(rows)
    pd.testing.assert_frame_equal(a,b[a.columns],check_dtype=False,check_exact=False,rtol=1e-14,atol=1e-14)
    for col in ['attack_rate','peak_incidence','last_active_day','active_day180']:
        assert (a[col].to_numpy()==b[col].to_numpy()).all(),col
    print('EXACT all columns 4 regimes, seconds',t,flush=True)
    # 24 дополнительных прогона, иной диапазон и независимые RNG потоков.
    checks=[]
    for s in scenarios(3,41818):
        for coupling in ['common','independent']:
            a,ta=run_scenario(s,.1,1,coupling);b,tb=run_scenario_numeric(s,.1,1,coupling)
            pd.testing.assert_frame_equal(pd.DataFrame(a),pd.DataFrame(b)[pd.DataFrame(a).columns],check_dtype=False,check_exact=True)
            checks.append({'scenario':s['scenario_id'],'coupling':coupling,'pandas_seconds':ta,'numeric_seconds':tb,'exact':True});print(checks[-1],flush=True)
    (ROOT/'output/results/ari_numeric_validation.json').write_text(json.dumps({'benchmark_runs':4,'additional_runs':24,'checks':checks,'seconds':time.perf_counter()-start},indent=2))
