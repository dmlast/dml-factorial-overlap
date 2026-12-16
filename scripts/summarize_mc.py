from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1]
for name in ['mc_pilot_poly','mc_final_poly','mc_sensitivity_boost']:
    path=ROOT/'output/results'/f'{name}.csv'
    if not path.exists():continue
    x=pd.read_csv(path);x[x.error.notna()].to_csv(ROOT/'tables'/f'{name}_failures.csv',index=False)
    gcols=['scenario','n','method','contrast','target']
    def f(g):
        e=g.estimate-g.truth;cover=(g.lo<=g.truth)&(g.hi>=g.truth);R=len(g)
        return pd.Series({'R':R,'truth':g.truth.iloc[0],'bias':e.mean(),'bias_mcse':e.std(ddof=1)/np.sqrt(R),'rmse':np.sqrt(np.mean(e*e)),'coverage':cover.mean(),'coverage_mcse':np.sqrt(cover.mean()*(1-cover.mean())/R),'ci_length':(g.hi-g.lo).mean(),'mean_se':g.se.mean(),'empirical_sd':g.estimate.std(),'median_ess11':g.ess3.median() if 'ess3' in g else np.nan})
    summary=x[x.error.isna()].groupby(gcols).apply(f,include_groups=False).reset_index();summary.to_csv(ROOT/'tables'/f'{name}_summary.csv',index=False)
    print(name,'failed',x.error.notna().sum());print(summary[(summary.n==1000)&(summary.contrast=='interaction')][['scenario','method','bias','rmse','coverage','R']].to_string(index=False))

# HTE coverage is relative to each honestly trained proxy and its fixed groups.
hpath=ROOT/'output/results/hte_mc.csv'
if hpath.exists():
    x=pd.read_csv(hpath)
    x[x.error.notna()].to_csv(ROOT/'tables/hte_mc_failures.csv',index=False)
    def hte_summary(g):
        error=g.estimate-g.truth;cov=g.covered.astype(float).mean();R=len(g)
        return pd.Series({'R':R,'coverage':cov,'coverage_mcse':np.sqrt(cov*(1-cov)/R),'bias':error.mean(),'rmse':np.sqrt(np.mean(error**2)),'holm_reject_rate':g.holm_reject.dropna().astype(float).mean()})
    h=x[x.error.isna()].groupby(['scenario','parameter']).apply(hte_summary,include_groups=False).reset_index()
    old=ROOT/'tables/hte_mc_summary.csv'
    if old.exists():
        prior=pd.read_csv(old)
        # Verify that adding this reproducible aggregation preserves frozen results.
        if len(prior)==len(h):np.testing.assert_allclose(h.select_dtypes('number'),prior.select_dtypes('number'),equal_nan=True,rtol=1e-10,atol=1e-12)
    h.to_csv(old,index=False)
