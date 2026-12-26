import sys,time,json
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
from sklearn.metrics import classification_report

if not torch.cuda.is_available():
    raise SystemExit("Requires CUDA and bitsandbytes")
torch.manual_seed(42)
cache=Path(sys.argv[1] if len(sys.argv)>1 else 'cache')
print(torch.cuda.get_device_name(),flush=True)
train,test=[pd.read_parquet(cache/f'{s}.parquet') for s in ('train','test')]
base='Qwen/Qwen2.5-1.5B-Instruct'
tok=AutoTokenizer.from_pretrained(base,padding_side='left')
labels=list('esci')
tokens=[tok.encode(x.upper(),add_special_tokens=False) for x in labels]
assert all(len(x)==1 for x in tokens)
ids=[x[0] for x in tokens]
dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
model=AutoModelForCausalLM.from_pretrained(base,device_map={'':0},quantization_config=BitsAndBytesConfig(
    load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=dtype))
model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=False)
model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
def batch(d):
    prompts=[]
    for row in d.itertuples():
        msg=f"Classify shopping relevance. E exact, S substitute, C complement, I irrelevant. Reply with one letter. Query: {row.query[:150]} Product: {row.title[:250]}"
        prompts.append(tok.apply_chat_template([{'role':'user','content':msg}],tokenize=False,add_generation_prompt=True))
    return tok(prompts,padding=True,truncation=True,max_length=192,return_tensors='pt').to('cuda')
def logits(d):
    with torch.autocast('cuda',dtype=torch.float16):
        return model(**batch(d),use_cache=False,logits_to_keep=1).logits[:,-1,ids].float()
@torch.inference_mode()
def score(name):
    model.eval()
    preds=[]
    torch.cuda.synchronize()
    start=time.perf_counter()
    for i in range(0,len(test),24):
        if i%600==0: print(name,i,flush=True)
        preds.extend(np.array(labels)[logits(test.iloc[i:i+24]).argmax(1).cpu().numpy()])
    elapsed=time.perf_counter()-start
    out=classification_report(test.label,preds,output_dict=True,zero_division=0)
    out['seconds_per_1000']=elapsed*1000/len(test)
    print(name,out,flush=True)
    Path(name+'.json').write_text(json.dumps(out,indent=2))
    test.assign(prediction=preds).to_csv(name+'.csv',index=False)
weekly=pd.read_csv(Path(__file__).resolve().parents[1]/'InsightGuard'/'weekly.csv')
weekly=weekly[weekly.week_start>='2011-09-05'].copy()
claims=[]
model.eval()
with torch.inference_mode():
    for i in range(0,len(weekly),16):
        prompts=[]
        for r in weekly.iloc[i:i+16].itertuples():
            msg=f"Weekly retail report for {r.market}. Week starting {r.week_start}. Last week gross GBP {r.previous:.2f}. This week gross GBP {r.revenue:.2f}. Calculate the percentage change relative to last week rounded to one decimal. Write only Revenue rose by X% for {r.week_start} or Revenue fell by X% for {r.week_start}. Use a positive magnitude."
            prompts.append(tok.apply_chat_template([{'role':'user','content':msg}],tokenize=False,add_generation_prompt=True))
        x=tok(prompts,padding=True,truncation=True,max_length=192,return_tensors='pt').to('cuda')
        with torch.autocast('cuda',dtype=torch.float16):
            output=model.generate(**x,max_new_tokens=40,do_sample=False,pad_token_id=tok.pad_token_id)
        claims.extend(tok.batch_decode(output[:,x.input_ids.shape[1]:],skip_special_tokens=True))
weekly.assign(claim=claims).to_csv('generated.csv',index=False)
print("Generated",len(claims),flush=True)

score('qwen_base')
model.train()
opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
shuffled=train.sample(n=3072,random_state=42)
for pos in range(0,len(shuffled),16):
    opt.zero_grad(set_to_none=True)
    mean_loss=0
    for offset in (0,8):
        chunk=shuffled.iloc[pos+offset:pos+offset+8]
        target=torch.tensor([labels.index(x) for x in chunk.label],device='cuda')
        with torch.autocast('cuda',dtype=torch.float16):
            part=torch.nn.functional.cross_entropy(logits(chunk),target)/2
        part.backward()
        mean_loss+=part.item()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    if pos%320==0:
        print(pos,mean_loss,flush=True)
        model.save_pretrained('adapter')
model.save_pretrained('adapter')
score('qwen_qlora')
