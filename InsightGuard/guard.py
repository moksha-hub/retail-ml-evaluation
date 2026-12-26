"""Verify one weekly claim against a selected market-week record."""
import re

def verify(sentence, row, detector=None):
    pattern=r'(Revenue|Orders) (rose|fell|was|were|grew|dropped) (?:by )?(£?)(\d+(?:\.\d+)?)(%?) for (\d{4}-\d{2}-\d{2})(.*)'
    match=re.fullmatch(pattern,sentence.strip().rstrip('.'),re.I)
    if not match:
        return ['unparsed']
    metric,verb,currency,value,pct,date,tail=match.groups()
    metric,verb=metric.lower(),verb.lower()
    issues=[]
    if date!=str(row['week_start'])[:10]:
        issues.append('period')
    if pct:
        if metric!='revenue' or currency or verb not in ('rose','grew','fell','dropped'):
            issues.append('unit')
        signed=float(value)*(-1 if verb in ('fell','dropped') else 1)
        if signed!=float(row['growth']):
            issues.append('growth')
    elif bool(currency)!=(metric=='revenue') or verb not in ('was','were'):
        issues.append('unit')
    elif float(value)!=float(row[metric]):
        issues.append('amount')
    if tail.strip():
        if re.search(r'driven by|because of',tail,re.I) or (detector is not None and detector.predict([tail.strip()])[0]):
            issues.append('unsupported cause')
        elif tail.strip().lower() not in ('in the selected market','across recorded sales','in this market','according to invoices'):
            issues.append('unknown qualifier')
    return issues
