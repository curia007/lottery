import numpy as np,json,joblib,itertools,datetime as dt,tempfile,os
from repository import ROOT,GAMES,load,digest,atomic
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

def groups(g):return ['Day','Night'] if g.startswith('pick') else ['Main']
def history(g,d):return [r for r in load(g) if r['date']>=GAMES[g][-1] and r.get('draw','Main')==d]
def encode(g,rows):
 _,k,m,b,bm,_=GAMES[g]; a=np.array([[r[f'num{i+1}'] for i in range(k)] for r in rows]);
 if g.startswith('pick'): y=np.eye(10)[a].reshape(len(a),-1); base=np.full(k*10,.1)
 else:
  y=np.eye(m)[a-1].sum(1); base=np.full(m,k/m)
  if b:y=np.concatenate([y,np.eye(bm)[[r[b]-1 for r in rows]]],1); base=np.r_[base,np.full(bm,1/bm)]
 return a,y,base

def features(a,y,dates,i):
 h=a[:i]; z=y[:i]; out=[h[-j] for j in (1,2,3,5)]+[h[-1]-h[-2],z.mean(0)]
 for w in (7,14,30,60):
  v=h[-w:]; q=z[-w:]; out.extend([v.mean(0),v.std(0),v.min(0),v.max(0),q.mean(0),q[len(q)//2:].mean(0)-q[:len(q)//2].mean(0)])
 last=np.where(z>0,np.arange(i)[:,None],-1).max(0); out.extend([i-1-last,dates[i-1]-dates[np.maximum(last,0)],np.array([dates[i-1]-dates[i-2]])]); return np.concatenate(out).astype('float32')
def matrix(g,rows):
 a,y,base=encode(g,rows); dates=np.array([dt.date.fromisoformat(r['date']).toordinal() for r in rows]); x=np.stack([features(a,y,dates,i) for i in range(30,len(rows)+1)]); return x[:-1],y[30:],x[-1:],base

def network(n,o):
 import mlx.nn as nn
 return nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,o))
def score(p,y):
 p=np.clip(p,1e-6,1-1e-6); return float(-(y*np.log(p)+(1-y)*np.log(1-p)).mean())
def train(g,d,epochs=40,skip_mlx=False):
 rows=history(g,d)
 if len(rows)<80: raise ValueError('Need at least 80 current-era draws')
 x,y,_,base=matrix(g,rows); n=len(x); a=int(n*.7); b=int(n*.85); scaler=StandardScaler().fit(x[:a]); x=scaler.transform(x).astype('float32'); y=y.astype('float32'); folder=ROOT/'models'/f'{g}_{d.lower()}'; folder.mkdir(parents=True,exist_ok=True)
 candidates={}; val={'uniform':score(base,y[a:b])}; test={'uniform':score(base,y[b:])}
 for name,model in [('linear',LinearRegression()),('forest',RandomForestRegressor(n_estimators=100,min_samples_leaf=8,n_jobs=-1,random_state=42))]:
  model.fit(x[:a],y[:a]); candidates[name]=model; val[name]=score(model.predict(x[a:b]),y[a:b]); test[name]=score(model.predict(x[b:]),y[b:])
 if not skip_mlx:
  import mlx.core as mx,mlx.nn as nn,mlx.optimizers as optim
  mx.random.seed(42); model=network(x.shape[1],y.shape[1]); opt=optim.Adam(1e-3); rng=np.random.default_rng(42)
  def loss(m,xx,yy):return mx.mean((mx.sigmoid(m(xx))-yy)**2)
  grad=nn.value_and_grad(model,loss); best=float('inf'); checkpoint=folder/'network.npz'
  for _ in range(epochs):
   ids=rng.permutation(a)
   for i in range(0,a,64):
    j=ids[i:i+64]; l,gr=grad(model,mx.array(x[j]),mx.array(y[j])); opt.update(model,gr); mx.eval(model.parameters(),opt.state)
   s=score(np.array(mx.sigmoid(model(mx.array(x[a:b])))),y[a:b])
   if s<best:best=s; model.save_weights(str(checkpoint))
  model.load_weights(str(checkpoint)); val['mlx']=best; test['mlx']=score(np.array(mx.sigmoid(model(mx.array(x[b:])))),y[b:])
 winner=min(val,key=val.get); best_trained=min((k for k in val if k!='uniform'),key=val.get)
 if best_trained in candidates:joblib.dump(candidates[best_trained],folder/'winner.joblib')
 joblib.dump(scaler,folder/'scaler.joblib'); report={'winner':winner,'best_trained':best_trained,'validation':val,'test_selected':test[winner],'test_uniform':test['uniform'],'input':x.shape[1],'output':y.shape[1],'dataset_sha256':digest(g),'counts':[a,b-a,n-b],'last_date':rows[-1]['date'],'skip_mlx':skip_mlx}; atomic(folder/'report.json',json.dumps(report,indent=2)); return report

def train_game(g,epochs=40,skip_mlx=False,only_stale=False):
 for d in groups(g):
  p=ROOT/'models'/f'{g}_{d.lower()}'/'report.json'
  if only_stale and p.exists() and json.loads(p.read_text())['dataset_sha256']==digest(g):continue
  print(g,d,train(g,d,epochs,skip_mlx))

def statistics(g,d):
 rows=history(g,d); a,y,base=encode(g,rows); return {'draws':len(rows),'latest':rows[-1],'frequency':y.sum(0).astype(int).tolist(),'recent_frequency':y[-30:].sum(0).astype(int).tolist(),'gap_draws':(len(y)-1-np.where(y>0,np.arange(len(y))[:,None],-1).max(0)).tolist(),'uniform_expected_rate':base.tolist(),'note':'Digit positions or white-ball indicators followed by bonus indicators.'}
def predict(g,d,count=5,mode='exact',strategy='model'):
 rows=history(g,d); a,y,base=encode(g,rows); folder=ROOT/'models'/f'{g}_{d.lower()}'; report=json.loads((folder/'report.json').read_text()); name=report['winner']; dates=np.array([dt.date.fromisoformat(r['date']).toordinal() for r in rows]); next_x=features(a,y,dates,len(rows))[None,:]; xx=joblib.load(folder/'scaler.joblib').transform(next_x).astype('float32'); p=base.copy()
 if name=='mlx':
  import mlx.core as mx
  model=network(report['input'],report['output']); model.load_weights(str(folder/'network.npz')); p=np.array(mx.sigmoid(model(mx.array(xx))))[0]
 elif name!='uniform':p=joblib.load(folder/'winner.joblib').predict(xx)[0]
 p=np.clip(p,1e-6,1); freq=y[-30:].mean(0)
 if strategy=='hot':p=freq+.01
 elif strategy=='cold':p=1-freq+.01
 elif strategy=='mixed':p=.5*p+.5*base
 rng=np.random.default_rng(); _,k,m,bonus,bm,_=GAMES[g]; tickets={}
 if g.startswith('pick'):
  p=p.reshape(k,10); p=p/p.sum(1,keepdims=True)
  for t in itertools.product(range(10),repeat=k):
   key=''.join(map(str,sorted(t) if mode=='any' else t)); tickets[key]=tickets.get(key,0)+float(np.prod(p[np.arange(k),t]))
 else:
  for _ in range(max(2000,count*100)):
   t=sorted(rng.choice(np.arange(1,m+1),k,replace=False,p=p[:m]/p[:m].sum()).tolist()); s=float(np.log(p[np.array(t)-1]).sum()); key=' '.join(map(str,t))
   if bonus:
    q=p[m:]/p[m:].sum(); v=int(rng.choice(np.arange(1,bm+1),p=q)); key+=f' + {v}'; s+=float(np.log(q[v-1]))
   tickets[key]=s
 return {'model':name,'strategy':strategy,'stale':report['dataset_sha256']!=digest(g),'tickets':[k for k,v in sorted(tickets.items(),key=lambda z:-z[1])[:count]],'warning':'Experimental rankings only; no demonstrated advantage over random draws.'}
