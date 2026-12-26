"""Run from the project directory. Optional first argument is a data cache."""
import gzip, json, sys, re
from pathlib import Path
from urllib.request import urlretrieve
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score
import torch
from transformers import BertTokenizerFast, BertForSequenceClassification

cache = Path(sys.argv[1] if len(sys.argv)>1 else 'cache')
cache.mkdir(exist_ok=True)
torch.manual_seed(42)
torch.set_num_threads(4)
labels = list('esci')

def pairs(part):
    path = cache/f'{part}.gz'
    if not path.exists():
        urlretrieve(f'https://huggingface.co/datasets/metarank/esci/resolve/main/{part}-small.json.gz',path)
    with gzip.open(path) as lines:
        for line in lines:
            x=json.loads(line)
            q=' '.join(x['query'].casefold().split())
            for label in labels:
                for item in x[label] or []:
                    if item['title']:
                        yield q,item['title'],label

def sample(part,n):
    df=pd.DataFrame(pairs(part),columns=['query','title','label']).drop_duplicates(['query','title'],keep=False)
    return df.sample(min(n,len(df)),random_state=42).reset_index(drop=True)

pool=sample('train',16000)
a,b=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=42).split(pool,groups=pool['query']))
train,valid=pool.iloc[a],pool.iloc[b]
test=sample('test',4200)
test=test[~test['query'].isin(pool['query'])]
for name,d in [('train',train),('valid',valid),('test',test)]:
    print(name,len(d),d.label.value_counts().to_dict(),flush=True)
    d.to_parquet(cache/f'{name}.parquet',index=False)

base=str(cache/'bert') if (cache/'bert').exists() else 'prajjwal1/bert-tiny'
tok=BertTokenizerFast.from_pretrained(base)
model=BertForSequenceClassification.from_pretrained(base,num_labels=4)
opt=torch.optim.AdamW(model.parameters(),lr=7e-5)
weights=torch.tensor([len(train)/sum(train.label==x) for x in labels]).sqrt()
loss_fn=torch.nn.CrossEntropyLoss(weight=weights)
def encode(d):
    return tok(d['query'].tolist(),d.title.tolist(),padding='max_length',max_length=48,truncation=True,return_tensors='pt')
X=encode(train)
Y=torch.tensor([labels.index(x) for x in train.label])
V=encode(valid)
best=-1
for epoch in range(3):
    model.train()
    for step,idx in enumerate(torch.randperm(len(train)).split(64)):
        opt.zero_grad()
        logits=model(**{k:v[idx] for k,v in X.items()}).logits
        loss=loss_fn(logits,Y[idx])
        loss.backward()
        opt.step()
        if step%50==0: print(epoch,step,float(loss.detach()),flush=True)
    model.eval()
    with torch.inference_mode():
        pred=torch.cat([model(**{k:v[i:i+128] for k,v in V.items()}).logits for i in range(0,len(valid),128)]).argmax(1)
    score=f1_score(valid.label,np.array(labels)[pred.numpy()],average='macro')
    print('validation macro F1',score,flush=True)
    if score>best:
        best=score
        model.save_pretrained('model')
        tok.save_pretrained('model')

