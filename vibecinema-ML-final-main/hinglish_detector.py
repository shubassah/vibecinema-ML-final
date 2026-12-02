"""Original learned TF-IDF + logistic regression coefficients, exported without pickle."""
import json,math,os,re
from collections import Counter
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent/'model'
_vocab=json.loads((P/'hinglish_vocab.json').read_text())
with np.load(P/'hinglish_weights.npz',allow_pickle=False) as f:
    _idf=f['idf'];_coef=f['coef'];_intercept=float(f['intercept'][0]);THRESHOLD=float(os.environ.get('HINGLISH_THRESHOLD',float(f['threshold'])))
def squeeze(t):return re.sub(r'(.)\1{2,}',r'\1',str(t).lower())
def available():return True
def threshold():return THRESHOLD
def hinglish_prob(text):
    counts=Counter()
    for word in squeeze(text).split():
        w=' '+word+' '
        for n in range(2,6):
            for offset in range(max(1,len(w)-n+1)):
                idx=_vocab.get(w[offset:offset+n])
                if idx is not None:counts[idx]+=1
            if len(w)<=n:break
    z=_intercept
    if counts:
        idx=np.fromiter(counts,dtype=np.int64); val=(1+np.log(np.fromiter(counts.values(),dtype=np.float64)))*_idf[idx]
        norm=np.linalg.norm(val)
        if norm:z+=float(val@_coef[idx]/norm)
    return 1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))
def hinglish_probs(texts):return [hinglish_prob(t) for t in texts]
def is_hinglish(text):return hinglish_prob(text)>=THRESHOLD
def flags(texts):return [is_hinglish(t) for t in texts]
