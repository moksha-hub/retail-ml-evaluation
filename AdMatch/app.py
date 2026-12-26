from pathlib import Path
import streamlit as st
import pandas as pd
import torch
from transformers import BertForSequenceClassification,BertTokenizerFast

st.set_page_config(page_title="AdMatch · Relevance lab",layout="wide")
st.caption("ADMatch   /   RETAIL SEARCH     •     EXPERIMENT 01")
st.title("Would you show this product?")
st.write("Test the fine-tuned BERT-Tiny checkpoint on a query and a product title.")
@st.cache_resource
def load():
    return BertTokenizerFast.from_pretrained('model'),BertForSequenceClassification.from_pretrained('model').eval()
q=st.text_input("Shopping query","iphone 13 phone case")
t=st.text_area("Product title","Protective silicone case for Apple iPhone 13, black")
if q.strip() and t.strip():
    tok,model=load()
    with torch.inference_mode():
        scores=model(**tok(q.lower(),t,truncation=True,max_length=48,return_tensors='pt')).logits.softmax(-1)[0].numpy()
    names=['Exact','Substitute','Complement','Irrelevant']
    st.subheader(names[int(scores.argmax())])
    for label,p in zip(names,scores):
        st.progress(float(p),text=f"{label}  ·  {p:.1%}")
    st.caption("Uncalibrated scores. Review decisions before using them for ad placement.")
st.divider()
st.subheader("Inspect the holdout")
d=pd.read_csv('predictions.csv',keep_default_na=False)
method=st.radio('Predictor',['BERT-Tiny','TF-IDF','Overlap trees'],horizontal=True)
truth=st.selectbox("Reference label",['All','e','s','c','i'])
if truth!='All': d=d[d.label==truth]
if st.checkbox("Only errors",True): d=d[d.label!=d[method]]
st.write(f"{len(d):,} pairs · e exact / s substitute / c complement / i irrelevant")
st.dataframe(d[['query','title','label',method,method+'_score']],hide_index=True)

