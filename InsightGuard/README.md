# InsightGuard | Can we trust a weekly retail claim?

**Decision — pilot strict checks with a reviewer.** Adding a text classifier changed zero accept/review decisions. The strict policy flagged every deliberately corrupted claim and also escalated one in five correct claims. It is too early to automate client report approval.

## Generated claims

A separate [Colab experiment](../README.md) asked Qwen2.5-1.5B-Instruct to calculate 143 growth rates from weekly totals. Every answer required review. The audit uses raw outputs in Experiment/generated.csv and checks the arithmetic independently, even when the model omitted the requested date. See Experiment/claim_audit.csv for corrected claims. The following table covers only the original controlled tests.

## Evidence

The source is [Chen, D. (2015), Online Retail, UCI Machine Learning Repository](https://doi.org/10.24432/C5BW33), CC BY 4.0. This project transforms invoices into weekly aggregates and constructed claims. No customer identifiers are needed. DuckDB reads 541,909 invoice lines, excludes cancelled invoices, nonpositive quantities and prices, drops partial boundary weeks and compares only consecutive market weeks. Gross sales include all eligible lines in GBP. These are not net sales. Orders count distinct invoices.

427 market-week comparisons yielded 2,556 training claims and 1,573 test claims. The test starts 5 September 2011 and introduces new wording. The positive class means a faulty claim. For this benchmark, any review request counts as a positive prediction.

|Policy|Precision|Recall|F1|Errors missed|Valid claims flagged|
|---|---:|---:|---:|---:|---:|
|Numbers and keywords|81.0%|70.9%|75.6%|250|143|
|TF-IDF logistic regression|61.7%|70.2%|65.6%|256|374|
|Strict rules|85.7%|100%|92.3%|0|143|
|Strict rules plus classifier|85.7%|100%|92.3%|0|143|

All 143 false alarms come from one unseen correct phrasing, “Weekly sales totalled …”. The keyword policy missed unfamiliar explanations for changes in revenue. The strict policy sends unknown qualifiers and unparsed statements to review. The hybrid adds a reason for some escalations. It cannot change the strict policy's binary decision by design. Measured p95 was 0.006 ms for strict checks and 0.484 ms for hybrid checks on this machine, excluding SQL, model loading and UI. These tiny timings are sensitive to system load.

## Limits and next experiment

These are controlled edits of real totals. The proportions of errors and repeated templates are artificial. The experiment measures coverage of specific tests. It does not estimate accuracy on naturally generated reports. This grammar checks one sentence at a time within a preselected market. It cannot detect missing KPIs, assess campaign causality or handle general prose.

Before a pilot, collect fresh model reports, preserve raw outputs, and have two reviewers independently label claims using invoice evidence. Mark unverifiable explanations separately. Resolve disagreements before scoring. Freeze a second time window before extending the parser. Measure reviewer minutes and false approvals per 100 reports.

## Run from this folder with Python 3.11

Double-click run.cmd on the configured Windows machine. For a clean environment use these commands.

~~~sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
~~~

To reproduce the benchmark, run these commands in order.

~~~sh
python prepare.py
python benchmark.py
python -m pytest -q
~~~

weekly.csv contains the evidence. predictions.csv links each test claim to its market and week. Blank decision cells mean pass. metrics.json stores class reports, timings and confusion matrices with clean then faulty as the label order. Tests independently check sign reversal, stale dates, units, appended claims, unique orders, missing weeks and cancellations.

