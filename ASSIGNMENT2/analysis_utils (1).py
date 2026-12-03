from pathlib import Path
import re
import numpy as np
import pandas as pd
CACHE=Path('private_cache')
MODES=('naive','burst','symmetric')
FEATURES=['sentiment','log_len','has_question','has_exclaim','has_media','hours_since_midnight','is_weekend','log_prev_gap','prev_from_them','log_n_msgs','is_me','first','duration']
def make_units(raw,mode):
    rows=[]
    for pid,g in raw.groupby('pid',sort=False):
        g=g.sort_values('t',kind='stable').reset_index(drop=True); t=g.t.to_numpy(); who=g.sender.to_numpy(); groups=[]
        for i in range(len(g)):
            if groups and mode!='naive' and (mode=='symmetric' or who[i]=='me') and who[i]==who[i-1] and t[i]-t[i-1]<600: groups[-1].append(i)
            else: groups.append([i])
        incoming=t[who=='them']; ends={u[-1] for u in groups} if mode=='burst' else {i for i in range(len(g)) if who[i]=='me' and (i==len(g)-1 or who[i+1]!='me' or t[i+1]-t[i]>=600)}
        for u in groups:
            a,b=u[0],u[-1]; r=g.iloc[b].to_dict(); j=np.searchsorted(incoming,t[b],side='right'); delay=incoming[j]-t[b] if who[b]=='me' and j<len(incoming) else np.nan
            r.update(text=' '.join(g.text.iloc[u]),has_media=g.has_media.iloc[u].max(),n_msgs=len(u),prev_gap=t[a]-t[a-1] if a else np.nan,prev_from_them=int(a>0 and who[a-1]=='them'),delay=delay,y=np.log1p(delay) if delay<=86400 else np.nan,matched=b in ends and who[b]=='me',duration=np.log1p(t[b]-t[a]),first=int(a==0),is_me=int(who[b]=='me'))
            rows.append(r)
    d=pd.DataFrame(rows).drop(columns=['chat_id','from_id'],errors='ignore'); d['log_len']=np.log1p(d.text.str.len()); d['has_question']=d.text.str.contains('?',regex=False).astype(int); d['has_exclaim']=d.text.str.contains('!',regex=False).astype(int); d['hours_since_midnight']=d.dt.dt.hour+d.dt.dt.minute/60; d['is_weekend']=(d.dt.dt.dayofweek>=5).astype(int); d['log_prev_gap']=np.log1p(d.prev_gap); d['log_n_msgs']=np.log(d.n_msgs); return d

def load(mode): return pd.read_pickle(CACHE/f'{mode}.pkl')
def embeddings(mode,d):
    E=np.load(CACHE/f'{mode}_emb.npy'); assert len(E)==len(d), 'Regenerate embeddings after preparing data'; return E

def split_sentences(t): return [s.strip() for s in re.split(r'(?<=[.!?…])\s+|\n+',t) if s.strip()]
def score_texts(texts,classifier):
    out={}
    for i in range(0,len(texts),128):
        batch=texts[i:i+128]; results=classifier(batch,batch_size=32,truncation=True,max_length=512)
        for t,r in zip(batch,results):
            p={x['label'].lower():x['score'] for x in r}; assert 'positive' in p and 'negative' in p,p; out[t]=p['positive']-p['negative']
    return out

def folds(groups,seed=0,k=5):
    names,counts=np.unique(groups,return_counts=True); rng=np.random.default_rng(seed); order=rng.permutation(len(names)); order=order[np.argsort(-counts[order],kind='stable')]; bins=[[] for _ in range(min(k,len(names)))]; sizes=np.zeros(len(bins))
    for i in order:
        j=sizes.argmin(); bins[j].append(names[i]); sizes[j]+=counts[i]
    return bins

def context_anomalies(d,E,k=10):
    A=d[['pid','message_id','sender','text','dt']].copy(); s=d.transformer_sentiment.to_numpy(); length=d.log_len.to_numpy()
    for col in ['semantic_surprise','sentiment_surprise','style_surprise']: A[col]=np.nan
    for idx in d.groupby('pid').indices.values():
        for j,i in enumerate(idx):
            if j<3: continue
            prev=idx[max(0,j-k):j]; valid=prev[np.linalg.norm(E[prev],axis=1)>0]
            if len(valid) and np.linalg.norm(E[i])>0:
                mu=E[valid].mean(0); A.loc[i,'semantic_surprise']=1-E[i]@mu/max(np.linalg.norm(mu),1e-8)
            for v,col in [(s,'sentiment_surprise'),(length,'style_surprise')]:
                x=v[prev]; x=x[np.isfinite(x)]
                if len(x)>=3 and np.isfinite(v[i]):
                    med=np.median(x); A.loc[i,col]=abs(v[i]-med)/(1.4826*np.median(abs(x-med))+.1)
    return A
