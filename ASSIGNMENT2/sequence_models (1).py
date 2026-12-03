from analysis_utils import *
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor,RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import GroupShuffleSplit
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
class Net(nn.Module):
    def __init__(self,p,out=1):
        super().__init__(); self.rnn=nn.LSTM(p,64,batch_first=True); self.head=nn.Linear(64,out)
    def forward(self,x): return self.head(self.rnn(x)[0][:,-1])
def windows(X,groups,ids,L,previous=False):
    out=np.zeros((len(ids),L,X.shape[1]+1),np.float32); starts={}
    for i,g in enumerate(groups): starts.setdefault(g,i)
    for j,i in enumerate(ids):
        end=i if previous else i+1; a=max(starts[groups[i]],end-L); n=end-a
        if n: out[j,-n:,:-1]=X[a:end]; out[j,-n:,-1]=1
    return out

def fit_net(x,y,vx,vy,tx,epochs=20,seed=0):
    torch.manual_seed(seed); model=Net(x.shape[-1],y.shape[1]).to(DEVICE); opt=torch.optim.Adam(model.parameters(),lr=.001); best=float('inf'); state=None; stale=0
    loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y.astype('float32'))),batch_size=128,shuffle=True)
    def predict(a):
        model.eval()
        with torch.no_grad(): return np.concatenate([model(torch.from_numpy(b).to(DEVICE)).cpu().numpy() for b in np.array_split(a,max(1,int(np.ceil(len(a)/256))))])
    for _ in range(epochs):
        model.train()
        for a,b in loader:
            opt.zero_grad(); loss=(model(a.to(DEVICE))-b.to(DEVICE)).square().mean(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1); opt.step()
        val=np.mean((predict(vx)-vy)**2)
        if val<best: best=val; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; stale=0
        else: stale+=1
        if stale>=4: break
    model.load_state_dict(state); return predict(tx)

def run_experiment(seeds=(0,),epochs=20,lengths=(1,5,10,25,50,100),modes=MODES):
    metrics=[]; predictions=[]; base=load('naive'); eligible=base.y.notna();
    for seed in seeds:
        bins=folds(base.pid[eligible].to_numpy(),seed)
        for mode in modes:
            d=load(mode); E=embeddings(mode,d); g=d.pid.to_numpy(); y=d.y.to_numpy(); ok=np.isfinite(y); matched=d.matched.to_numpy();
            A=context_anomalies(d,E)[['semantic_surprise','sentiment_surprise','style_surprise']].to_numpy()
            num=pd.concat([d[FEATURES+['age']],pd.get_dummies(d[['relationship','sex','lang_group']],dtype=float)],axis=1).to_numpy(float)
            for f,testnames in enumerate(bins):
                test=np.isin(g,testnames); val=np.isin(g,bins[(f+1)%len(bins)]); train=~(test|val); outer=~test
                tr,va,te=[np.flatnonzero(m&ok) for m in [train,val,test]]; full=np.flatnonzero(outer&ok)
                if min(len(tr),len(va),len(te))==0: continue
                def record(name,L,p):
                    err=y[te]-p; baseline=y[full].mean(); m=matched[te]; denom=np.sum((y[te]-baseline)**2); mb=y[full[matched[full]]].mean(); md=np.sum((y[te][m]-mb)**2)
                    metrics.append(dict(seed=seed,fold=f,mode=mode,model=name,length=L,rmse=np.sqrt(np.mean(err**2)),mae=np.mean(abs(err)),r2=1-np.sum(err**2)/denom if denom else np.nan,matched_r2=1-np.sum(err[m]**2)/md if md else np.nan))
                    predictions.append(pd.DataFrame(dict(seed=seed,fold=f,mode=mode,model=name,length=L,message_id=d.message_id.iloc[te].to_numpy(),pid=g[te],y=y[te],pred=p,matched=m)))
                imp=SimpleImputer(strategy='median').fit(num[outer]); X=StandardScaler().fit(imp.transform(num[outer])).transform(imp.transform(num)).astype('float32')
                record('Mean baseline',1,np.full(len(te),y[full].mean()))
                for name,model in [('OLS',LinearRegression()),('Random forest',RandomForestRegressor(n_estimators=300,min_samples_leaf=30,max_features=.5,n_jobs=-1,random_state=42)),('Gradient boosting',GradientBoostingRegressor(n_estimators=250,max_depth=3,min_samples_leaf=30,learning_rate=.03,subsample=.7,random_state=42)),('MLP',MLPRegressor(hidden_layer_sizes=(64,),max_iter=100,random_state=seed))]:
                    model.fit(X[full],y[full]); record(name,1,model.predict(X[te]))
                W=windows(X,g,np.arange(len(d)),5).reshape(len(d),-1); model=GradientBoostingRegressor(n_estimators=100,min_samples_leaf=30,random_state=seed).fit(W[full],y[full]); record('Lagged boosting',5,model.predict(W[te])); del W
                imp=SimpleImputer(strategy='median').fit(num[train]); X=StandardScaler().fit(imp.transform(num[train])).transform(imp.transform(num)).astype('float32'); Z=PCA(n_components=min(16,train.sum(),E.shape[1]),random_state=seed).fit(E[train]).transform(E).astype('float32')
                s=d.transformer_sentiment.to_numpy(); rolling=d.groupby('pid').transformer_sentiment.transform(lambda v:v.shift().rolling(10,min_periods=1).mean()).to_numpy(); extra=np.column_stack([s,rolling,A]); imp=SimpleImputer(strategy='median').fit(extra[train]); extra=StandardScaler().fit(imp.transform(extra[train])).transform(imp.transform(extra)).astype('float32')
                for name,F in [('LSTM numerical',X),('LSTM semantic',np.column_stack([X,Z])),('LSTM combined',np.column_stack([X,Z,extra]))]:
                    for L in lengths:
                        p=fit_net(windows(F,g,tr,L),y[tr,None],windows(F,g,va,L),y[va,None],windows(F,g,te,L),epochs,seed).ravel(); record(name,L,p)
                print(seed,mode,f,flush=True)
    return pd.DataFrame(metrics),pd.concat(predictions,ignore_index=True)

def compare_autoencoders(E,g,dims=(2,8,16,32,64)):
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(E,groups=g)); rows=[]; rng=np.random.default_rng(42); sample=rng.choice(te,min(1000,len(te)),replace=False); k=min(10,len(sample)-1)
    def neighbors(z): return NearestNeighbors(n_neighbors=k+1).fit(z).kneighbors(z,return_distance=False)[:,1:]
    ref=neighbors(E[sample]);
    for dim in dims:
        if dim>min(len(tr),E.shape[1]): continue
        p=PCA(dim,random_state=42).fit(E[tr]); z=p.transform(E[sample]); rec=p.inverse_transform(p.transform(E[te])); rows.append(dict(model='PCA',dim=dim,mse=np.mean((rec-E[te])**2),neighbor_overlap=np.mean([len(set(a)&set(b))/k for a,b in zip(ref,neighbors(z))])))
        torch.manual_seed(42); enc=nn.Sequential(nn.Linear(E.shape[1],128),nn.ReLU(),nn.Linear(128,dim)).to(DEVICE); dec=nn.Sequential(nn.Linear(dim,128),nn.ReLU(),nn.Linear(128,E.shape[1])).to(DEVICE); opt=torch.optim.Adam(list(enc.parameters())+list(dec.parameters()),lr=.001)
        for _ in range(30):
            for (x,) in DataLoader(TensorDataset(torch.tensor(E[tr],dtype=torch.float32)),batch_size=256,shuffle=True):
                x=x.to(DEVICE); opt.zero_grad(); loss=(dec(enc(x))-x).square().mean(); loss.backward(); opt.step()
        with torch.no_grad():
            z=enc(torch.tensor(E[sample],dtype=torch.float32,device=DEVICE)).cpu().numpy(); rec=dec(enc(torch.tensor(E[te],dtype=torch.float32,device=DEVICE))).cpu().numpy()
        rows.append(dict(model='Autoencoder',dim=dim,mse=np.mean((rec-E[te])**2),neighbor_overlap=np.mean([len(set(a)&set(b))/k for a,b in zip(ref,neighbors(z))])))
    return pd.DataFrame(rows)

def next_embedding_surprise(d,E):
    g=d.pid.to_numpy(); out=np.full(len(d),np.nan); valid=(np.linalg.norm(E,axis=1)>0)&(~d['first'].astype(bool).to_numpy()); bins=folds(g)
    for f,names in enumerate(bins):
        test=np.isin(g,names); val=np.isin(g,bins[(f+1)%len(bins)]); train=~(test|val); tr,va,te=[np.flatnonzero(m&valid) for m in [train,val,test]]
        if min(len(tr),len(va),len(te))==0: continue
        pca=PCA(min(32,train.sum(),E.shape[1]),random_state=42).fit(E[train]); Z=pca.transform(E).astype('float32'); pred=fit_net(windows(Z,g,tr,10,True),Z[tr],windows(Z,g,va,10,True),Z[va],windows(Z,g,te,10,True),15); out[te]=np.mean((pred-Z[te])**2,axis=1)
    return out
