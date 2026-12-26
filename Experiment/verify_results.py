"""Validate exported Colab results against local data. Run in Experiment."""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import re, sys, json
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'InsightGuard'))
from guard import verify

def audit():
    # Reference computed from the two sales totals independently of the checker.
    weekly=pd.read_csv(root.parent/'InsightGuard/weekly.csv',dtype=str)
    weekly=weekly[weekly.week_start>='2011-09-05']
    generated=pd.read_csv(root/'generated.csv',keep_default_na=False,dtype=str)
    d=weekly.merge(generated[['week_start','market','claim']],on=['week_start','market'],validate='1:1')
    assert len(d)==len(weekly)==len(generated)
    def judge(r):
        prev=Decimal(r.previous)
        delta=((Decimal(r.revenue)-prev)*100/prev).quantize(Decimal('.1'),rounding=ROUND_HALF_UP)
        assert delta==Decimal(r.growth)
        s=r.claim.strip().lower()
        percentages=re.findall(r'([+-]?\d+(?:\.\d+)?)\s*%',s)
        directions=re.findall(r'\b(rose|fell|increased|decreased|grew|dropped|declined)\b',s)
        if len(percentages)!=1 or len(directions)!=1:
            return 'unresolved'
        n=Decimal(percentages[0])
        if n<0: return 'unresolved'
        if directions[0] in ('fell','decreased','dropped'): n=-n
        if n==delta: return 'matches'
        return 'wrong direction' if n*delta<0 else 'wrong magnitude'
    d['reference']=[judge(r) for r in d.itertuples()]
    d['date_present']=[r.week_start in r.claim for r in d.itertuples()]
    d['corrected']=[f"Revenue {'rose' if float(r.growth)>=0 else 'fell'} by {abs(float(r.growth)):.1f}% for {r.week_start}." for r in d.itertuples()]
    assert all(not verify(r.corrected,r._asdict()) for r in d.itertuples())
    d['flags']=[', '.join(verify(r.claim,r._asdict())) for r in d.itertuples()]
    d.to_csv(root/'claim_audit.csv',index=False)
    print(pd.crosstab(d.reference,d['flags']!=''))

def compare():
    d=pd.read_csv(root.parent/'AdMatch/predictions.csv',keep_default_na=False)
    results={}
    for method in ['qwen_base','qwen_qlora']:
        y=pd.read_csv(root/(method+'.csv'),keep_default_na=False)
        assert d[['query','title','label']].equals(y[['query','title','label']])
        assert set(y.prediction)<=set('esci')
        d[method]=y.prediction
        report=classification_report(d.label,y.prediction,output_dict=True,zero_division=0)
        original=json.loads((root/(method+'.json')).read_text())
        assert np.isclose(report['macro avg']['f1-score'],original['macro avg']['f1-score'])
        results[method]=dict(report=report,seconds_per_1k=original['seconds_per_1000'],
            confusion=confusion_matrix(d.label,y.prediction,labels=list('esci')).tolist())
        print(method,report['macro avg'],report['i'],results[method]['seconds_per_1k'])
    codes,unique=pd.factorize(d['query'])
    matrices=np.zeros((len(unique),3,4,4),dtype=int)
    def idx(col):return pd.Categorical(d[col],categories=list('esci')).codes
    for i,method in enumerate(['qwen_qlora','qwen_base','Overlap trees']):
        np.add.at(matrices,(codes,i,idx('label'),idx(method)),1)
    rng=np.random.default_rng(42)
    gaps=[]
    for _ in range(2000):
        m=matrices[rng.integers(len(unique),size=len(unique))].sum(axis=0)
        f=(2*m.diagonal(axis1=1,axis2=2)/(m.sum(axis=1)+m.sum(axis=2))).mean(axis=1)
        gaps.append(f[0]-f[1:])
    results['gap_ci_vs_base_and_trees']=np.percentile(gaps,[2.5,97.5],axis=0).tolist()
    print(results['gap_ci_vs_base_and_trees'])
    (root/'verified.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    audit()
    compare()

