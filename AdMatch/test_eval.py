from evaluate import features
import json,pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score

def test_numbers():
    assert features('iphone 13','iphone 14 case')[4]==1
    assert features('iphone 13','iphone 13 case')[4]==0
def test_overlap():
    assert features('red mug','red mug set')[2]==1
    assert features('red mug','yellow plate')[2]==0
def test_metrics():
    d=pd.read_csv('predictions.csv',keep_default_na=False)
    for name,m in json.loads(Path('metrics.json').read_text()).items():
        assert abs(f1_score(d.label,d[name],average='macro')-m['report']['macro avg']['f1-score'])<1e-8
        assert sum(map(sum,m['confusion']))==len(d)

