#!/usr/bin/env python3
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd
from dml_preprint.estimation import *
from joblib import Parallel,delayed

NUM=['AGE','RDELAY','RSBP']
CAT=['RCONSC','SEX','RSLEEP','RATRIAL','RCT','RVISINF','RHEP24','RASP3']+[f'RDEF{i}' for i in range(1,9)]+['STYPE']
LEVELS={k:['Y','N','C','U','MISSING'] for k in CAT}
LEVELS.update(RCONSC=['F','D','U','MISSING'],SEX=['M','F','MISSING'],STYPE=['TACS','PACS','POCS','LACS','OTH','MISSING'])

def clean():
    df=pd.read_csv(ROOT/'data_raw/ist/IST_corrected.csv',encoding='latin1',low_memory=False)
    assert len(df)==19435 and df.RXASP.isin(['Y','N']).all() and df.RXHEP.isin(['L','M','H','N']).all()
    df['row_id']=np.arange(len(df));df['A']=(df.RXASP=='Y').astype(int);df['B']=(df.RXHEP!='N').astype(int);df['D']=df.A+2*df.B
    df['death14']=df.ID14.where(df.SET14D==1)
    df['death_depend6']=df.OCCODE.map({1:1.,2:1.,3:0.,4:0.})
    x=df[NUM].copy()
    for k in CAT:
        vals=df[k].fillna('MISSING').astype(str);unknown=set(vals)-set(LEVELS[k])
        if unknown: raise ValueError((k,unknown))
        # Уровни фиксированы словарём, никаких оценённых статистик всей выборки.
        for val in LEVELS[k][1:]:x[k+'_'+val]=(vals==val).astype(float)
    return df,x

def bounds(df,outcome):
    risk=[]
    for j in range(4):
        v=df.loc[df.D==j,outcome];risk.append([v.sum()/len(v),(v.sum()+v.isna().sum())/len(v)])
    out=[]
    for cn,c in CONTRASTS.items():
        lo=sum(c[j]*risk[j][0 if c[j]>0 else 1] for j in range(4));hi=sum(c[j]*risk[j][1 if c[j]>0 else 0] for j in range(4))
        out.append({'outcome':outcome,'contrast':cn,'lower':lo,'upper':hi,'meaning':'Identification interval for unadjusted finite-sample arm contrast; not confidence interval'})
    return out

def analysis(df,X,outcome,kind,label,p):
    valid=df[outcome].notna();data=df.loc[valid];xx=X.loc[valid].to_numpy(float);d=data.D.to_numpy();y=data[outcome].to_numpy();cl=data.HOSPNUM.to_numpy()
    mu,e,fold=crossfit(xx,d,y,kind,p,binary=True);ph=signals(y,d,mu,e);rows=[]
    for cn,c in CONTRASTS.items():
        v=ph@c
        rows.append({'label':label,'outcome':outcome,'contrast':cn,'method':kind,**average(ph,c)})
        rows.append({'label':label,'outcome':outcome,'contrast':cn,'method':kind+'_hospital_cluster',**summarize(v.mean(),v-v.mean(),clusters=cl)})
    hte,details=honest_hte(xx,d,y,kind,p,binary=True)
    cluster=heterogeneity(details['phi'],details['proxy'],details['cuts'],cl[details['main']])
    np.savez_compressed(ROOT/'output/results'/f'ist_{label}_scores.npz',row_id=data.row_id,mu=mu,e=e,fold=fold,phi=ph,main_row_id=data.row_id.to_numpy()[details['main']],proxy=details['proxy'],hte_phi=details['phi'],cutoffs=details['cuts'])
    return rows,{'ordinary':hte,'hospital_cluster':cluster}

def repeat(seed,X,d,y):
    h,_=honest_hte(X,d,y,'boost',[.25]*4,seed,binary=True)
    return {'seed':seed,'status':h['status'],'blp':h.get('blp',{}).get('estimate'), 'gap':h.get('gap',{}).get('estimate'),'holm_p_blp':h.get('holm_p_blp'),'holm_p_gap':h.get('holm_p_gap'),**{f'g{j}':g['estimate'] for j,g in enumerate(h.get('gates',[]))}}

def main():
    (ROOT/'output/results').mkdir(parents=True,exist_ok=True);df,X=clean();start=time.perf_counter()
    df.groupby('D').agg(n=('D','size'),deaths14=('death14','sum'),known14=('death14','count'),risk14=('death14','mean'),death_depend6=('death_depend6','mean'),known6=('death_depend6','count'),age=('AGE','mean')).to_csv(ROOT/'tables/ist_descriptive.csv')
    pd.DataFrame({'field':NUM+CAT,'timing':'baseline','missing':[int(df[c].isna().sum()) for c in NUM+CAT]}).to_csv(ROOT/'tables/ist_variable_map.csv',index=False)
    pd.DataFrame(bounds(df,'death14')+bounds(df,'death_depend6')).to_csv(ROOT/'tables/ist_missing_bounds.csv',index=False)
    results=[];htes={}
    for outcome,kind,label,sub,p in [('death14','boost','primary',df.index,[.25]*4),('death14','ridge','ridge',df.index,[.25]*4),('death_depend6','boost','six_month',df.index,[.25]*4),('death14','boost','low_dose',df.index[df.RXHEP.isin(['N','L'])],[1/3,1/3,1/6,1/6]),('death14','boost','estimated_propensity',df.index,None)]:
        r,h=analysis(df.loc[sub],X.loc[sub],outcome,kind,label,p);results+=r;htes[label]=h;print('completed',label,flush=True)
    pd.DataFrame(results).to_csv(ROOT/'tables/ist_effects.csv',index=False)
    (ROOT/'output/results/ist_hte.json').write_text(json.dumps(htes,ensure_ascii=False,indent=2))
    valid=df.death14.notna();xx=X.loc[valid].to_numpy(float);d=df.loc[valid,'D'].to_numpy();y=df.loc[valid,'death14'].to_numpy()
    reps=Parallel(n_jobs=3,verbose=10)(delayed(repeat)(seed,xx,d,y) for seed in range(20261017,20261067));pd.DataFrame(reps).to_csv(ROOT/'tables/ist_repeated_splits.csv',index=False)
    (ROOT/'output/results/ist_run.json').write_text(json.dumps({'seconds':time.perf_counter()-start,'n':len(df),'missing14':int(df.death14.isna().sum()),'missing6':int(df.death_depend6.isna().sum()),'columns':list(X.columns)},indent=2))
    print('DONE',time.perf_counter()-start,flush=True)
if __name__=='__main__': main()
