"""Compare models on the same held-out product pairs."""
from pathlib import Path
import sys, time, json, re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import torch
from transformers import BertTokenizerFast, BertForSequenceClassification

labels=list('esci')
def features(q,t):
    def words(s): return set(re.findall(r'\w+',s.casefold()))
    a,b=words(q),words(t)
    nums=set(re.findall(r'\d+',q))
    return [len(a),len(b),len(a&b)/max(1,len(a)),len(a&b)/max(1,len(b)),
            len(nums-set(re.findall(r'\d+',t))),int(q in t.lower()),
            sum(any(w.startswith(x) or x.startswith(w) for w in b) for x in a)/max(1,len(a)),
            int(bool(b&{'case','cover','replacement','compatible','accessory','holder'}))]

def run():
    cache=Path(sys.argv[1] if len(sys.argv)>1 else 'cache')
    train,valid,test=[pd.read_parquet(cache/f'{part}.parquet') for part in ['train','valid','test']]
    assert len(set(train['query'])&set(valid['query']))==0
    assert not set(test['query']) & (set(train['query'])|set(valid['query']))
    def pairs(d): return list(zip(d['query'],d.title))
    def docs(d): return [q+' [SEP] '+t for q,t in pairs(d)]
    def values(d): return [features(*p) for p in pairs(d)]
    tf=make_pipeline(TfidfVectorizer(max_features=24000,min_df=2),LogisticRegression(class_weight='balanced',max_iter=300,solver='lbfgs')).fit(docs(train),train.label)
    tree=HistGradientBoostingClassifier(random_state=42,class_weight='balanced',max_iter=70).fit(values(train),train.label)
    tok=BertTokenizerFast.from_pretrained('model')
    model=BertForSequenceClassification.from_pretrained('model').eval()
    @torch.inference_mode()
    def bert(d):
        out=[]
        for i in range(0,len(d),64):
            chunk=d.iloc[i:i+64]
            inputs=tok(chunk['query'].tolist(),chunk.title.tolist(),padding=True,truncation=True,max_length=48,return_tensors='pt')
            out.extend(model(**inputs).logits.softmax(-1).numpy())
        return np.array(out)
    def probs(est,x):
        return est.predict_proba(x)[:,[list(est.classes_).index(l) for l in labels]]
    methods={'TF-IDF':lambda d:probs(tf,docs(d)),'Overlap trees':lambda d:probs(tree,values(d)),'BERT-Tiny':bert}
    stats={}
    for name,fn in methods.items():
        pr=fn(test)
        y=np.array(labels)[pr.argmax(1)]
        test[name]=y
        test[name+'_score']=pr.max(1)
        timings=[]
        for i in range(101):
            d=test.iloc[i:i+1]
            start=time.perf_counter()
            fn(d)
            if i: timings.append(1000*(time.perf_counter()-start))
        stats[name]=dict(report=classification_report(test.label,y,labels=labels,output_dict=True,zero_division=0),
            confusion=confusion_matrix(test.label,y,labels=labels).tolist(),
            p50_ms=np.median(timings),p95_ms=np.percentile(timings,95),seconds_per_1k=np.mean(timings))
        print(name,stats[name]['report']['macro avg'],flush=True)
    test.to_csv('predictions.csv',index=False)
    test.sample(200,random_state=42)[['query','title']].assign(reviewer_label='',rationale='').to_csv('blind_review.csv',index=False)
    Path('metrics.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(limits=2):
        run()

