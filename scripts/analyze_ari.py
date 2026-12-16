import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd
from scipy.special import softmax
from scipy.stats import pearsonr,spearmanr
from dml_preprint.estimation import *

XCOL=['alpha','lmbd','baseline_teen','baseline_old','initial']

def main():
    data=pd.read_csv(ROOT/'output/results/ari_final_common.csv');c=CONTRASTS['interaction'];rep=data.pivot(index=['scenario_id','replicate'],columns='regime',values='attack_rate')
    reference=rep.loc[rep.index.get_level_values('replicate')>0].groupby(level=0).mean();truth=reference.to_numpy()@c
    contrasts=rep.to_numpy()@c;contr=pd.Series(contrasts,index=rep.index);mcse=contr.loc[contr.index.get_level_values('replicate')>0].groupby(level=0).std()/2
    base=data.drop_duplicates('scenario_id').sort_values('scenario_id').set_index('scenario_id');X=base[XCOL].to_numpy();observed=rep.xs(0,level='replicate').to_numpy();n=len(base)
    ref=pd.DataFrame({'scenario_id':base.index,'reference_interaction':truth,'reference_mcse':mcse.to_numpy(),**{f'mu{j}':reference[j].to_numpy() for j in range(4)}});ref.to_csv(ROOT/'tables/ari_reference.csv',index=False)
    rows=[];htes={};scored=[]
    for assignment,seed in [('balanced',821001),('weak',821002)]:
        z1=(X[:,0]-.725)/.175;z2=(X[:,1]-.235)/.115
        p=np.full((n,4),.25) if assignment=='balanced' else softmax(np.column_stack([np.zeros(n),.3*z1,-.3*z2,-1-.8*z1]),axis=1)
        d=(np.random.default_rng(seed).uniform(size=n)[:,None]>p.cumsum(1)[:,:3]).sum(1);y=observed[np.arange(n),d]
        pd.DataFrame({'scenario_id':base.index,'D':d,'Y':y,**{k:X[:,i] for i,k in enumerate(XCOL)},**{f'p{j}':p[:,j] for j in range(4)}}).to_csv(ROOT/'data_processed'/f'ari_observed_{assignment}.csv',index=False)
        # Known propensity varies with X: crossfit outcome models; replace e by known design.
        mu,_,fold=crossfit(X,d,y,'ridge',[.25]*4,seed)
        ph=signals(y,d,mu,p)
        for cn,cc in CONTRASTS.items():
            t=reference.to_numpy()@cc;h=1/(1/p).sum(1)
            rows.append({'assignment':assignment,'target':'population','contrast':cn,'reference':float(t.mean()),**average(ph,cc),**diagnostics(d,p)})
            rows.append({'assignment':assignment,'target':'overlap','contrast':cn,'reference':float(np.sum(h*t)/h.sum()),**overlap(y,d,mu,p,cc,known=True),**diagnostics(d,p)})
        # Auxiliary/main: весь scenario_id остаётся в одной части. Ни reference, ни hidden Y не учат S.
        aux,mainix=train_test_split(np.arange(n),test_size=.5,random_state=20261016,stratify=d)
        mm,_,_=crossfit(X[aux],d[aux],y[aux],'ridge',[.25]*4,seed)
        pseudo=signals(y[aux],d[aux],mm,p[aux])@c
        proxy=make_pipeline(SimpleImputer(),RandomForestRegressor(n_estimators=200,min_samples_leaf=10,max_features=.8,random_state=20261016))
        proxy.fit(X[aux],pseudo);cuts=np.quantile(proxy.predict(X[aux]),[1/3,2/3],method='inverted_cdf');s=proxy.predict(X[mainix])
        mm,_,=fit_predict(X[aux],d[aux],y[aux],X[mainix],'ridge',[.25]*4,seed)
        ps=signals(y[mainix],d[mainix],mm,p[mainix])@c;h=heterogeneity(ps,s,cuts)
        h['reference']=heterogeneity(truth[mainix],s,cuts)
        h['rank_correlation']=float(spearmanr(s,truth[mainix]).statistic);h['pearson_correlation']=float(pearsonr(s,truth[mainix]).statistic)
        h['reference_mean_mcse']=float(np.sqrt(np.sum(mcse.to_numpy()[mainix]**2))/len(mainix));h['arm_counts']=np.bincount(d,minlength=4).tolist();h['main_n']=len(mainix);htes[assignment]=h
        groups=np.searchsorted(cuts,s,side='left')
        scored.extend([{'assignment':assignment,'scenario_id':int(base.index[i]),'S':float(s[k]),'phi':float(ps[k]),'reference':float(truth[i]),'reference_mcse':float(mcse.iloc[i]),'group':int(groups[k])} for k,i in enumerate(mainix)])
    pd.DataFrame(rows).to_csv(ROOT/'tables/ari_effects.csv',index=False);pd.DataFrame(scored).to_csv(ROOT/'tables/ari_hte_scores.csv',index=False)
    (ROOT/'output/results/ari_hte.json').write_text(json.dumps(htes,indent=2,ensure_ascii=False))
    robustness=[]
    for file in ['ari_final_common.csv','ari_sensitivity_common.csv','ari_sensitivity_independent.csv']:
        x=pd.read_csv(ROOT/'output/results'/file);x=x[(x.scenario_id<30)&(x.replicate>0)]
        for inc,g in x.groupby('increment'):
            mat=g.pivot(index=['scenario_id','replicate'],columns='regime',values='attack_rate');v=mat.to_numpy()@c;st=pd.Series(v,index=mat.index).groupby(level=0)
            robustness.append({'source':file,'increment':inc,'scenarios':30,'reference_mean':float(st.mean().mean()),'reference_sd':float(st.mean().std()),'median_scenario_mcse':float((st.std()/2).median()),'mean_attack':g.attack_rate.mean()})
    pd.DataFrame(robustness).to_csv(ROOT/'tables/ari_sensitivity.csv',index=False)
    print(pd.DataFrame(rows)[['assignment','target','contrast','estimate','lo','hi','reference']].to_string(index=False));print('median reference MCSE',float(mcse.median()))
if __name__=='__main__':main()
