"""Evaluate deployed v2 API on a user-supplied held-out CSV: text,label.
Labels: Positive, Negative, Neutral, Hinglish. Reports coverage and directional precision.
Run: python evaluate_model.py validation.csv (model running on port 8200).
"""
import argparse,csv,json,os,urllib.request
from collections import Counter
p=argparse.ArgumentParser();p.add_argument("csv");p.add_argument("--url",default="http://127.0.0.1:8200");a=p.parse_args()
with open(a.csv,encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
if not rows: raise SystemExit("CSV is empty")
truth=[];pred=[];raw=[]
for i in range(0,len(rows),100):
    part=rows[i:i+100]
    req=urllib.request.Request(a.url.rstrip("/")+"/predict_batch",data=json.dumps({"texts":[r["text"] for r in part]}).encode(),headers={"Content-Type":"application/json","X-API-Key":os.getenv("SENTIMENT_API_KEY","")})
    with urllib.request.urlopen(req,timeout=120) as f: results=json.load(f)["results"]
    if len(results)!=len(part): raise RuntimeError("Result count mismatch")
    for row,result in zip(part,results):
        label=row["label"].strip().capitalize();reason=result.get("reason")
        if label not in {"Positive","Negative","Neutral","Hinglish"}:raise ValueError("Unknown label: "+label)
        truth.append(label);raw.append(result["label"])
        pred.append("Hinglish" if reason=="hinglish" else "Neutral" if reason=="neutral" else "Abstain" if reason else result["label"])
used=[i for i,x in enumerate(pred) if x in {"Positive","Negative"}]
raw_accuracy=sum(x==y for x,y in zip(raw,truth))/len(truth)
precision=sum(pred[i]==truth[i] for i in used)/len(used) if used else None
labels=["Positive","Negative","Neutral","Hinglish"]
f1={}
for l in labels:
    tp=sum(x==l and y==l for x,y in zip(pred,truth));fp=sum(x==l and y!=l for x,y in zip(pred,truth));fn=sum(x!=l and y==l for x,y in zip(pred,truth));f1[l]=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
print(json.dumps({"n":len(rows),"raw_label_accuracy":raw_accuracy,"pipeline_label_accuracy":sum(x==y for x,y in zip(pred,truth))/len(truth),"directional_coverage":len(used)/len(rows),"directional_precision":precision,"f1_by_class":f1,"predictions":dict(Counter(pred))},indent=2))
