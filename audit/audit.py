"""Baseline feasibility only. See README.md before mapping a release."""
from pathlib import Path
import pandas as pd
import sys
regions='MTA MTC MTP LTA LTC LTP MFC MFP LFC LFP'.split()
sizes=['size_'+r for r in regions]
parts=['fraction_'+r for r in regions]
keys=['id','side','visit']
meta='project site pa_ok native kl jsn_m jsn_l age sex bmi'.split()
def outcomes(frame):
    """Score complete, prevalidated size rows for both audit stages."""
    if frame[sizes].isna().any().any():
        raise ValueError("Incomplete outcome")
    d=frame.copy()
    s=d[sizes].to_numpy(float); f=d[parts].to_numpy(float)
    d['grade']=s.max(axis=1).astype(int)
    d['positive']=d.grade.ge(2)
    d['any_bml_size']=d.grade.ge(1)
    d['tibial']=(s[:,:6]>=2).any(axis=1)
    d['medial_tibial']=(s[:,:3]>=2).any(axis=1)
    d['early']=d.kl.le(2).astype('boolean').mask(d.kl.isna())
    d['dominant']=pd.Series(((s>=2)&(f==3)).any(axis=1),index=d.index,dtype='boolean')
    d.loc[(~d.dominant)&((s>=2)&pd.isna(f)).any(axis=1),'dominant']=pd.NA
    d['missing_covariate']=d[['age','bmi']].isna().any(axis=1)|d.sex.eq('')
    return d

def audit(path,out):
    d=pd.read_csv(path,dtype=str,keep_default_na=False).apply(lambda x:x.str.strip())
    need=keys+meta+sizes+parts
    if set(need)-set(d): raise ValueError('Missing columns '+str(set(need)-set(d)))
    if d.empty or d[keys+['project','site']].eq('').any().any(): raise ValueError('Empty table or missing keys/project/site')
    if not (d.visit.eq('V00')&d.side.isin(['L','R'])).all(): raise ValueError('Check side and visit')
    if d.duplicated(keys).any(): raise ValueError('Resolve duplicate knee visits first')
    for c in sizes+parts+['kl','jsn_m','jsn_l','pa_ok','native','age','bmi']:
        v=pd.to_numeric(d[c].replace('',None),errors='raise')
        high=4 if c=='kl' else 1 if c in ('pa_ok','native') else 3
        if c in ('age','bmi'):
            if (v.dropna()<=0).any(): raise ValueError(c)
        elif not v.dropna().isin(range(high+1)).all(): raise ValueError('Invalid code '+c)
        d[c]=v
    out=Path(out);out.mkdir(exist_ok=False,parents=True)
    flow=[]
    def count(s):
        flow.append([s,len(d),d.id.nunique()])
    count('Unique mapped baseline knees')
    for title,keep in [('Native knee',d.native.eq(1)),('Usable PA',d.pa_ok.eq(1)),('Complete 10 sizes',d[sizes].notna().all(axis=1)),('KL and JSN available',d[['kl','jsn_m','jsn_l']].notna().all(axis=1))]:
        d=d.loc[keep.loc[d.index]].copy()
        count(title)
    pd.DataFrame(flow,columns=['retained','knees','people']).to_csv(out/'flow.csv',index=False)
    if d.empty: raise ValueError('No eligible knees. Inspect flow.csv')
    d=outcomes(d)
    d.to_csv(out/'eligible_private.csv',index=False)
    rows=[]
    for col in ['all','kl','early','site','project']:
        for g,x in ([('all',d)] if col=='all' else d.groupby(col)):
            rows.append([col,g,len(x),x.id.nunique(),x.positive.sum(),x.loc[x.positive,'id'].nunique(),x.positive.mean(),x.any_bml_size.sum(),x.tibial.sum(),x.medial_tibial.sum(),x.dominant.sum(),x.dominant.isna().sum(),x.missing_covariate.sum()])
    pd.DataFrame(rows,columns='stratum group knees people positives positive_people prevalence any_size tibial_ge2 medial_tibial_ge2 dominant_ge2 dominant_unknown missing_covariates'.split()).to_csv(out/'counts.csv',index=False)
if __name__=='__main__':
    audit(*sys.argv[1:])
