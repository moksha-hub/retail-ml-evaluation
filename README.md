# Retail ML | Two deployment decisions

[AdMatch](AdMatch) · [InsightGuard](InsightGuard) · [QLoRA adapter](https://huggingface.co/mokshak/admatch-qwen-qlora) · [Run in Colab](https://colab.research.google.com/github/moksha-hub/retail-ml-evaluation/blob/main/Experiment/Retail_T4.ipynb)

[Download the offline dashboard](https://raw.githubusercontent.com/moksha-hub/retail-ml-evaluation/main/Evidence.html) and open it in your browser to explore model errors and audit weekly claims. Both experiments use public retail data. The projects simulate agency decisions and use no client information.

## AdMatch | Keep the tree model as the benchmark

On 4,200 query–product pairs, fine-tuning improved four-class macro F1 by **27.7 percentage points**. The 95% interval was +26.3 to +29.2 points using 2,000 paired bootstrap draws over whole queries. Against the tree model, the gap was −1.0 point with an interval from −2.8 to +0.9. The evidence does not establish an advantage over the cheaper baseline under the dashboard’s default rates.

| Model | Macro F1 | Irrelevant recall | Runtime |
|---|---:|---:|---|
| TF-IDF | 30.2% | 34.3% | CPU |
| Overlap trees | 35.7% | 47.4% | CPU |
| BERT-Tiny | 34.6% | 38.6% | CPU |
| Qwen2.5 1.5B Instruct, NF4 | 7.0% | 4.1% | 27.50 s per 1,000 on T4 |
| Same model with QLoRA | 34.7% | 42.2% | 31.22 s per 1,000 on T4 |

**Why we would hold back.** The untuned model chose complement 3,836 times. The tuned model chose it zero times, missing all 199 actual complements. Accuracy increased from 7.5% to 47.9% while one entire category disappeared. The weak baseline is specific to a one-letter prompt. Before another comparison, try alternative prompts and few-shot examples on validation data, oversample complements and freeze a new evaluation set.

**Compute.** One T4 ran NF4 quantization with FP16 autocast and rank-8 adapters on query and value projections. The adapter contains 1,089,536 parameters. Training used a seeded sample of 3,072 of 13,597 training pairs, two microbatches of eight per update and 192 AdamW updates. The first run ran out of memory and was excluded. Both published GPU scores come from the same fresh run using 24 examples per inference batch. At an illustrative $1 per GPU hour, one million predictions would cost $7.64 before and $8.67 after tuning. CPU results use single requests, so direct latency comparisons are inappropriate. No paid API, production bill or human review cost was measured.

## InsightGuard | Calculate first, then write

Qwen received two gross sales totals and a week for 143 market-week comparisons. It said revenue rose every time. **60 claims reversed the direction and 83 got the size wrong** at the requested one-decimal precision. Four also omitted the date. For Australia on 5 September 2011, gross sales fell from £2,941.72 to £147.70, a 95.0% drop. The model claimed a 16.3% increase.

All 143 outputs went to review. This sample contains no correct answers and cannot estimate false alarms. In the separate controlled test, strict checks flagged 143 of 715 valid claims. Compute the change in SQL and insert it into a constrained sentence. All 143 corrected sentences passed verification. Reserve human review for ambiguous wording or causal claims.

## Reproduce and inspect

1. Read AdMatch/README.md and InsightGuard/README.md for source attribution, splits, and local app instructions. The dashboard works offline. Run train.py from AdMatch before starting the CPU demo to create the BERT checkpoint.
2. Open Experiment/Retail_T4.ipynb in Colab for the complete GPU experiment with embedded inputs. For a rerun, extract the results into Experiment in a separate copy of this package.
3. From the package root run the commands below. The verifier compares each query, title and reference label to the original CPU test set, recomputes metrics, checks DuckDB growth against decimal arithmetic and tests the corrected sentences.

~~~sh
python -m pip install -r AdMatch/requirements.txt -r InsightGuard/requirements.txt
python Experiment/verify_results.py
python Experiment/render.py
~~~

Download the adapter from [Hugging Face](https://huggingface.co/mokshak/admatch-qwen-qlora). It requires the original Qwen base weights. The CSV files contain model predictions and the sentence audit. No independent human annotation or commercial hosted-model comparison has been performed. The 200-row review sheet remains blank for a blind audit.

