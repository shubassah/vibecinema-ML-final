"""Memory-bounded BERT inference using quantized weights and NumPy FP32 operations."""
import json, re, unicodedata as ud
from pathlib import Path
import numpy as np

class Tokenizer:
    def __init__(self, path):
        config=json.loads(Path(path).read_text())
        self.vocab=config['model']['vocab']
        self.special={x['content']:x['id'] for x in config['added_tokens'] if x['special']}
        self.pattern=re.compile('('+'|'.join(re.escape(x) for x in self.special)+')')
    @staticmethod
    def chinese(c):
        n=ord(c)
        return any(a<=n<=b for a,b in [(0x4e00,0x9fff),(0x3400,0x4dbf),(0x20000,0x2a6df),(0x2a700,0x2b73f),(0x2b740,0x2b81f),(0x2b820,0x2ceaf),(0xf900,0xfaff),(0x2f800,0x2fa1f)])
    def encode(self,text,max_length=128):
        out=[101]
        for part in self.pattern.split(text):
            if part in self.special:
                out.append(self.special[part]);continue
            chars=[]
            for c in part:
                cat=ud.category(c)
                if c in '\t\n\r' or cat=='Zs': chars.append(' ')
                elif ord(c) in (0,0xfffd) or cat in ('Cc','Cf'): continue
                elif self.chinese(c):chars.extend([' ',c,' '])
                else:chars.append(c)
            t=''.join(c for c in ud.normalize('NFD',''.join(chars).lower()) if ud.category(c)!='Mn')
            chars=[]
            for c in t:
                n=ord(c)
                if 33<=n<=47 or 58<=n<=64 or 91<=n<=96 or 123<=n<=126 or ud.category(c).startswith('P'):chars.extend([' ',c,' '])
                else:chars.append(c)
            for word in ''.join(chars).split():
                pieces=[];i=0
                if len(word)>100:out.append(100);continue
                while i<len(word):
                    for j in range(len(word),i,-1):
                        k=('##' if i else '')+word[i:j]
                        if k in self.vocab:pieces.append(self.vocab[k]);i=j;break
                    else:pieces=[100];break
                out.extend(pieces)
                if len(out)>=max_length-1:break
            if len(out)>=max_length-1:break
        return out[:max_length-1]+[102]

def softmax(x):
    y=np.exp(x-x.max(axis=-1,keepdims=True));return y/y.sum(axis=-1,keepdims=True)

def gelu(x):
    # Standard erf approximation; maximum absolute erf error about 1.5e-7.
    z=np.abs(x)*np.float32(0.7071067811865475); t=1/(1+np.float32(.3275911)*z)
    p=(((((np.float32(1.061405429)*t-np.float32(1.453152027))*t+np.float32(1.421413741))*t-np.float32(.284496736))*t+np.float32(.254829592))*t)
    return .5*x*(1+np.sign(x)*(1-p*np.exp(-z*z)))

class BertLite:
    def __init__(self,folder):
        p=Path(folder);self.tokenizer=Tokenizer(p/'tokenizer.json');self.w={}
        with np.load(p/'bert_int8.npz',allow_pickle=False) as a:
            for k in a.files:
                if k.endswith('__scale'):continue
                if k.endswith('__q'):
                    name=k[:-3];q=a[k];s=a[name+'__scale']
                    if name=='bert.embeddings.word_embeddings.weight':self.emb_q=q;self.emb_scale=s
                    else:self.w[name]=q.astype(np.float32)*s[:,None]
                else:self.w[k]=a[k]
        self.labels=[v for _,v in sorted(json.loads((p/'config.json').read_text())['id2label'].items(),key=lambda x:int(x[0]))]
    def linear(self,x,p):return x@self.w[p+'.weight'].T+self.w[p+'.bias']
    def norm(self,x,p):
        d=x-x.mean(axis=-1,keepdims=True);return d/np.sqrt(np.mean(d*d,axis=-1,keepdims=True)+np.float32(1e-12))*self.w[p+'.weight']+self.w[p+'.bias']
    def probabilities_ids(self,seq):
        b=len(seq);n=max(map(len,seq));ids=np.zeros((b,n),dtype=np.int64);mask=np.zeros((b,n),dtype=bool)
        for i,s in enumerate(seq):ids[i,:len(s)]=s;mask[i,:len(s)]=True
        x=self.emb_q[ids].astype(np.float32)*self.emb_scale[ids,None]+self.w['bert.embeddings.position_embeddings.weight'][:n]+self.w['bert.embeddings.token_type_embeddings.weight'][0]
        x=self.norm(x,'bert.embeddings.LayerNorm')
        for i in range(6):
            p=f'bert.encoder.layer.{i}'
            q,k,v=[self.linear(x,p+'.attention.self.'+z).reshape(b,n,12,32).transpose(0,2,1,3) for z in ('query','key','value')]
            att=(q@k.swapaxes(-1,-2))*np.float32(32**-.5);att=np.where(mask[:,None,None,:],att,np.float32(-10000))
            a=(softmax(att)@v).transpose(0,2,1,3).reshape(b,n,384)
            x=self.norm(x+self.linear(a,p+'.attention.output.dense'),p+'.attention.output.LayerNorm')
            x=self.norm(x+self.linear(gelu(self.linear(x,p+'.intermediate.dense')),p+'.output.dense'),p+'.output.LayerNorm')
        return softmax(self.linear(np.tanh(self.linear(x[:,0],'bert.pooler.dense')),'classifier'))
    def probabilities(self,texts,max_length=128):return self.probabilities_ids([self.tokenizer.encode(t,max_length) for t in texts])
