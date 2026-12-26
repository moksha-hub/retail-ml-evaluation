"""A temporal stress test. Labels describe controlled edits, never observed LLM error rates."""
import time,json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix
from guard import verify

def cases(df):
    for i,r in df.iterrows():
        date=r.week_start
        amount=f"Revenue was £{r.revenue:.2f} for {date}"
        orders=f"Orders were {r.orders} for {date}"
        direction='rose' if r.growth>=0 else 'fell'
        reverse='fell' if r.growth>=0 else 'rose'
        change=f"Revenue {direction} by {abs(r.growth):.1f}% for {date}"
        past=(pd.Timestamp(date)-pd.Timedelta(days=7)).date()
        hold=date>='2011-09-05'
        causes=['driven by advertising','because of email campaigns','thanks to paid search','due to promotions'] if not hold else ['attributed to advertising','following a boost from promotions','driven by email campaigns','thanks to influencer outreach']
        neutral=['in the selected market','across recorded sales'] if not hold else ['in this market','according to invoices']
        examples=[('clean',amount),('clean',orders),('clean',change),('clean',amount+' '+neutral[i%2]),
                  ('amount',f"Revenue was £{r.revenue+0.51:.2f} for {date}"),
                  ('orders',f"Orders were {r.orders+1} for {date}"),
                  ('period',orders.replace(date,str(past))),
                  ('cause',amount+' '+causes[i%4])]
        if r.growth:
            examples.append(('direction',change.replace(direction,reverse)))
        if hold:
            examples.extend([('clean',f"Weekly sales totalled £{r.revenue:.2f} for {date}"),
                             ('cause',amount+' on account of the relaunch')])
        for kind,text in examples:
            yield dict(row=i,week=date,market=r.market,kind=kind,text=text,error=int(kind!='clean'),hold=hold)

def fit(data):
    return make_pipeline(TfidfVectorizer(ngram_range=(1,2)),LogisticRegression(C=8,random_state=42)).fit(data.text,data.error)

def main():
    df=pd.read_csv('weekly.csv')
    data=pd.DataFrame(cases(df))
    train=data[~data.hold]
    test=data[data.hold].copy()
    model=fit(train)
    stats={}
    def rules(t,r):
        return [x for x in verify(t,r) if x!='unknown qualifier']
    def hybrid(t,r):
        issues=verify(t,r)
        if 'unknown qualifier' in issues and model.predict([t])[0]:
            return ['suspected unsupported cause']
        return issues
    records=df.to_dict('records')
    for name,fn in [('Numeric + keywords',rules),('Text classifier',lambda t,r:['flag'] if model.predict([t])[0] else []),('Strict rules',verify),('Hybrid review',hybrid)]:
        elapsed=[]
        reasons=[]
        for x in test.itertuples():
            start=time.perf_counter()
            flags=fn(x.text,records[x.row])
            elapsed.append(1000*(time.perf_counter()-start))
            reasons.append(', '.join(flags))
        test[name]=reasons
        pred=np.array(reasons)!=''
        stats[name]=dict(report=classification_report(test.error,pred.astype(int),output_dict=True,zero_division=0),
                         confusion=confusion_matrix(test.error,pred.astype(int)).tolist(),
                         p50_ms=np.median(elapsed),p95_ms=np.percentile(elapsed,95),seconds_per_1k=np.mean(elapsed))
        print(name,stats[name]['confusion'])
    print(len(train),len(test))
    Path('metrics.json').write_text(json.dumps(stats,indent=2))
    test.to_csv('predictions.csv',index=False)
if __name__=='__main__':
    main()

