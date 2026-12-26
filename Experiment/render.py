from pathlib import Path
import json,csv
root=Path(__file__).resolve().parent
def read(file):return list(csv.DictReader(file.open(encoding='utf8')))
v=json.loads((root/'verified.json').read_text())
rows=read(root.parent/'AdMatch/predictions.csv')
for method,name in [('qwen_base','Qwen base'),('qwen_qlora','Qwen QLoRA')]:
    for r,y in zip(rows,read(root/(method+'.csv'))):
        r[name]=y['prediction']
claims=read(root/'claim_audit.csv')
data=[dict(metrics={**json.loads((root.parent/'AdMatch/metrics.json').read_text()),'Qwen base':v['qwen_base'],'Qwen QLoRA':v['qwen_qlora']},rows=rows),
dict(metrics=json.loads((root.parent/'InsightGuard/metrics.json').read_text()),rows=read(root.parent/'InsightGuard/predictions.csv')),dict(rows=claims)]
html=(root/'template.html').read_text(encoding='utf8')
(root.parent/'Evidence.html').write_text(html.replace('DATA_HERE',json.dumps(data).replace('<',r'\u003c')),encoding='utf8')
