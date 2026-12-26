from pathlib import Path
import sys, zipfile, duckdb
import pandas as pd
from urllib.request import urlretrieve

cache=Path(sys.argv[1] if len(sys.argv)>1 else 'cache')
cache.mkdir(exist_ok=True)
path=cache/'retail.zip'
if not path.exists():
    urlretrieve('https://archive.ics.uci.edu/static/public/352/online+retail.zip',path)
with zipfile.ZipFile(path) as z, z.open('Online Retail.xlsx') as f:
    transactions=pd.read_excel(f,usecols=['InvoiceNo','Quantity','InvoiceDate','UnitPrice','Country'],dtype={'InvoiceNo':str})
weekly=duckdb.sql(Path('weekly.sql').read_text()).df()
weekly.to_csv('weekly.csv',index=False)
print(len(transactions),len(weekly),weekly.head())
