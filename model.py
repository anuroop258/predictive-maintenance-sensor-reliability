"""Fixed-window regressors with train-only preprocessing."""
import numpy as np
import torch
from torch import nn
from data import SENSORS
WINDOW=20
CAP=125.

def windows(frame, final_only=False):
    xs,ys,ids=[],[],[]
    for unit,g in frame.groupby('unit',sort=True):
        g=g.sort_values('cycle'); a=g[SENSORS].to_numpy(dtype=np.float32)
        ends=[len(g)] if final_only else range(1,len(g)+1)
        for end in ends:
            w=a[max(0,end-WINDOW):end]; w=np.pad(w,((WINDOW-len(w),0),(0,0)),mode='edge')
            xs.append(w);ys.append(min(float(g.rul.iloc[end-1]),CAP));ids.append(int(unit))
    return np.asarray(xs),np.asarray(ys),np.asarray(ids)

def fit_scaler(x):
    flat=x.reshape(-1,x.shape[-1]).astype(np.float64); med=np.nanmedian(flat,axis=0); scale=np.nanstd(flat,axis=0)
    active=scale>1e-6
    return {'median':med,'scale':np.where(active,scale,1.),'active':active}

def transform(x,s):
    a=x[...,s['active']]; med=s['median'][s['active']]; scale=s['scale'][s['active']]
    miss=~np.isfinite(a); z=(np.where(miss,med,a)-med)/scale
    return np.concatenate([z,miss.astype(np.float32)],axis=-1).astype(np.float32)

def features(z):
    t=np.arange(z.shape[1],dtype=np.float32); t-=t.mean()
    slope=(z*t[None,:,None]).sum(1)/(t*t).sum()
    return np.concatenate([z[:,-1],z.mean(1),z.std(1),slope],axis=1)

def corrupt(x,s,kind,seed=42):
    y=x.copy(); rng=np.random.default_rng(seed); active=np.flatnonzero(s['active'])
    if kind=='clean': return y
    if kind=='dropout':
        # Different missing sensor per engine/window; full channel unavailable.
        for i in range(len(y)):
            y[i,:,rng.choice(active,size=max(1,len(active)//5),replace=False)]=np.nan
    elif kind=='bias':
        for i in range(len(y)):
            cols=rng.choice(active,size=max(1,len(active)//5),replace=False)
            y[i,:,cols]+=rng.choice([-1.,1.],size=(len(cols),1))*s['scale'][cols,None]*1.5
    else: raise ValueError(kind)
    return y

class CNN(nn.Module):
    def __init__(self,channels):
        super().__init__(); self.net=nn.Sequential(nn.Conv1d(channels,32,3,padding=1),nn.ReLU(),nn.Conv1d(32,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(32,1))
    def forward(self,x): return self.net(x.transpose(1,2)).squeeze(-1)*CAP

def fit_cnn(z,y,epochs,seed):
    torch.manual_seed(seed); m=CNN(z.shape[-1]); opt=torch.optim.Adam(m.parameters(),lr=.003)
    ds=torch.utils.data.TensorDataset(torch.from_numpy(z),torch.as_tensor(y,dtype=torch.float32)/CAP)
    gen=torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for xb,yb in torch.utils.data.DataLoader(ds,batch_size=128,shuffle=True,generator=gen):
            opt.zero_grad(); loss=nn.functional.mse_loss(m(xb)/CAP,yb);loss.backward();opt.step()
    return m.eval()

def predict(model,z):
    if isinstance(model,nn.Module):
        with torch.no_grad(): y=model(torch.from_numpy(z)).numpy()
    else: y=model.predict(features(z))
    return np.clip(y,0,CAP)
