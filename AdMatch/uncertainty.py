"""Paired bootstrap over whole queries, preserving within-query dependence."""
import pandas as pd
import numpy as np
d=pd.read_csv('predictions.csv',keep_default_na=False)
groups,names=pd.factorize(d['query'])
counts=np.zeros((len(names),2,4,4),dtype=np.int32)
def code(col):
    return pd.Categorical(d[col],categories=list('esci')).codes
for i,method in enumerate(['Overlap trees','BERT-Tiny']):
    np.add.at(counts,(groups,i,code('label'),code(method)),1)
def gap(x):
    c=x.sum(axis=0)
    f=2*c.diagonal(axis1=1,axis2=2)/(c.sum(axis=1)+c.sum(axis=2))
    return f[0].mean()-f[1].mean()
rng=np.random.default_rng(42)
draws=[gap(counts[rng.integers(len(names),size=len(names))]) for _ in range(2000)]
print(len(names),gap(counts),np.percentile(draws,[2.5,97.5]))
