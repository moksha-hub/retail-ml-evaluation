import pandas as pd
import duckdb
from pathlib import Path
from guard import verify
row=dict(week_start='2011-10-10',orders=10,revenue=200,growth=-20)
def test_sign():
    assert not verify('Revenue fell by 20% for 2011-10-10',row)
    assert 'growth' in verify('Revenue rose by 20% for 2011-10-10',row)
def test_qualifier():
    assert 'unsupported cause' in verify('Revenue was £200 for 2011-10-10 driven by ads',row)
    assert verify('Revenue was £200 for 2011-10-10 and orders doubled',row)
def test_units_period():
    assert verify('Orders were £10 for 2011-10-10',row)
    assert verify('Orders were 10 for 2011-10-03',row)
    assert not verify('Orders were 10 for 2011-10-10',row)
def test_sql():
    transactions=pd.DataFrame(dict(InvoiceNo=['1','2','2','C3','4','5'],Quantity=[1,1,2,5,-1,1],
        UnitPrice=[10,4,2,55,2,5],Country=['UK']*6,
        InvoiceDate=pd.to_datetime(['2011-01-03']+['2011-01-10']*4+['2011-01-24'])))
    d=duckdb.sql(Path('weekly.sql').read_text()).df()
    assert len(d)==1 and d.iloc[0].orders==1 and d.iloc[0].growth==-20

