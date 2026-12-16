"""Короткий однопроцессный benchmark; измерения не подменяют полный experiment."""
import sys,time,resource,json,platform
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from dml_preprint.ari import scenarios,run_scenario_numeric
start=time.perf_counter();rows=[]
for s in scenarios(10,991711):
 r,_=run_scenario_numeric(s,.2,3,horizon=30);rows.extend(r)
usage=resource.getrusage(resource.RUSAGE_SELF)
peak=usage.ru_maxrss/(1024**2 if platform.system()=='Darwin' else 1024)
result={'runs':len(rows),'horizon_days':30,'processes':1,'wall_seconds':time.perf_counter()-start,'cpu_seconds':usage.ru_utime+usage.ru_stime,'peak_rss_MiB':peak,'interpretation':'Short-run single-process benchmark; not full-grid memory measurement'}
(ROOT/'output/results/ari_runtime_benchmark.json').write_text(json.dumps(result,indent=2));print(result)
