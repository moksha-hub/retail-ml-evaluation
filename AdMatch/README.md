# AdMatch | Should a small encoder decide product relevance?

**Decision — keep human review.** The fine-tuned encoder improved on TF-IDF but failed to establish an advantage over a small tree model. It labelled 270 of 682 irrelevant results as exact matches. Neither candidate has enough evidence to make automatic placement decisions.

## Results on 4,200 held-out pairs

|Model|Macro precision|Macro recall|Macro F1|Irrelevant recall|p95 per pair|
|---|---:|---:|---:|---:|---:|
|TF-IDF + logistic regression|30.1%|32.3%|30.2%|34.3%|1.56 ms|
|Overlap features + gradient boosting|36.0%|38.6%|35.7%|47.4%|2.81 ms|
|Fine-tuned BERT-Tiny|39.3%|35.2%|34.6%|38.6%|11.65 ms|

The tree model led by 1.12 percentage points of macro F1. A paired bootstrap over 3,256 normalized queries gave a 95% percentile interval of −1.31 to +3.42 points (2,000 draws). The interval includes zero. We cannot confidently rank their quality on new queries. The encoder was slower in this run. Latency includes feature extraction or tokenization and prediction on 100 single requests after one warm-up. It excludes loading, networking and UI.

The encoder recovered 1,264 of 1,805 exact matches but only 12 of 199 complements. It marked 888 substitutes as exact. That distinction matters when users specify a particular brand, size or model. A focused follow-up should annotate attribute mismatches and distinguish an accessory from the main item. These are hypotheses to test.

## Data and model card

Source: [Metarank's compact ESCI / ESCI-S distribution](https://huggingface.co/datasets/metarank/esci), derived from [Amazon shopping queries](https://github.com/amazon-science/esci-data) and ESCI-S. This is a sampled benchmark, not the official leaderboard split or actual ad conversion data. The target is product relevance. No spend or revenue lift can be inferred.

We lowercase and trim query whitespace, remove repeated query/title pairs within each partition and sample with seed 42. We split the training sample by query into 13,597 training and 2,403 validation rows. The test comes from the separate test file, excluding shared queries. Product titles may repeat across distinct queries. Models see only the query and title. Descriptions, product metadata and user history are excluded.

The encoder uses [prajjwal1/bert-tiny](https://huggingface.co/prajjwal1/bert-tiny), 4,386,436 parameters including a four-way head. Full CPU fine-tuning used AdamW, learning rate 0.00007, batches of 64, 48 tokens and inverse square-root frequency weights. Validation macro F1 was 25.8%, 30.2% and 33.3% after successive epochs. Training saves the best validation checkpoint locally. Class order in metrics.json and model outputs is e, s, c, i. Softmax values are uncalibrated.

## Run with Python 3.11

Train the BERT checkpoint first. For another environment, run these commands from this folder.

~~~sh
python -m pip install -r requirements.txt
python train.py`npython -m streamlit run app.py
~~~

For a fresh training run, execute the following in a copy of the folder. Training downloads the source files and replaces the checkpoint. Evaluation regenerates the blank review sheet, so save completed reviews separately.

~~~sh
python train.py
python evaluate.py
python uncertainty.py
python -m pytest -q
~~~

The completed GPU experiment is documented in [the experiment report](../README.md). Run the self-contained Retail_T4 notebook in Experiment on a T4 to reproduce it. Alternatively, after train.py, use python qwen_gpu.py in a CUDA environment with the packages specified in the notebook. The notebook embeds the exact training and test splits. The live CPU demo uses BERT-Tiny. The offline dashboard includes both Qwen runs.

## Review protocol

blind_review.csv holds 200 unlabeled pairs. Independently assign e for a product satisfying the request, s for a viable alternative, c for a related item used alongside it, or i for unrelated. Mark ambiguous rows with ? and explain what information is missing. Have a second reviewer label the same rows without seeing predictions. Resolve disagreements and report agreement before using the audited set. This sheet is for diagnosis. Reserve a fresh holdout for the next model.

Tests check numerical feature extraction, token overlap, confusion totals and an independent recomputation of macro F1 from saved predictions. The evaluation also asserts query separation. The offline dashboard shows per-row results and hypothetical CPU cost. No hosted-model savings have been measured.


