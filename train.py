"""Fixed FD001 benchmark. Model selection uses validation engines only."""
import argparse,json,platform,time
from pathlib import Path
import joblib,numpy as np,pandas as pd,torch,sklearn
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error,mean_squared_error
from data import load,fixture,SENSORS
from xgboost import XGBRegressor
from deep import fit_lstm,predict_lstm
from artifacts import save
from reporting import reports,track
from model import windows,fit_scaler,transform,features,corrupt,fit_cnn,predict,CAP
SCENARIOS=['clean','dropout','bias']
def metrics(y,p):
    d=p-y
    return {'mae':float(mean_absolute_error(y,p)),'rmse':float(np.sqrt(mean_squared_error(y,p))), 'nasa_asymmetric_score':float(np.where(d<0,np.expm1(-d/13),np.expm1(d/10)).sum()),'n':len(y)}
def split(frame,seed=17):
    a,b=train_test_split(sorted(frame.unit.unique()),test_size=.25,random_state=seed)
    tr=frame[frame.unit.isin(a)]; va=frame[frame.unit.isin(b)]
    # One predetermined truncated trajectory per validation engine; no test labels involved.
    rng=np.random.default_rng(seed); out=[]
    for _,g in va.groupby('unit'):
        end=int(rng.integers(max(1,len(g)//2),len(g)+1));out.append(g.iloc[:end])
    return tr,pd.concat(out),a,b

def run(data_path,out,smoke=False,epochs=10,backend="tensorflow",tracking_uri="sqlite:///mlflow.db",skip_tracking=False):
    if backend != "tensorflow" and not smoke: print("Official data, Keras Torch backend; native TensorFlow not verified", flush=True)
    if not skip_tracking: import mlflow
    torch.set_num_threads(2); start=time.monotonic(); out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise ValueError("Output directory must be empty")
    tr,te=fixture() if smoke else load(data_path);tr,va,a,b=split(tr)
    x,y,_=windows(tr);vx,vy,_=windows(va,True);tx,ty,ids=windows(te,True)
    s=fit_scaler(x); z=transform(x,s); az=transform(corrupt(x,s,'dropout',1),s); bz=transform(corrupt(x,s,'bias',2),s)
    Xaug=np.concatenate([z,az,bz]); yaug=np.tile(y,3)
    print(f"Training engines={len(a)}, validation={len(b)}, test={len(ids)}, training windows={len(x)}, active sensors={int(s['active'].sum())}",flush=True)
    models={'mean':DummyRegressor().fit(features(z),y),'ridge':Ridge(alpha=10).fit(features(z),y), 'hist_gbdt':HistGradientBoostingRegressor(max_iter=100,random_state=17).fit(features(z),y), 'cnn_clean':fit_cnn(z,y,epochs,17),'cnn_robust':fit_cnn(Xaug,yaug,epochs,17)}
    print("Classical baselines and CNNs trained",flush=True)
    models["xgb_clean"]=XGBRegressor(n_estimators=120,max_depth=4,learning_rate=.05,n_jobs=2,random_state=17).fit(features(z),y)
    models["xgb_robust"]=XGBRegressor(n_estimators=120,max_depth=4,learning_rate=.05,n_jobs=2,random_state=17).fit(features(Xaug),yaug)
    print("XGBoost models trained",flush=True)
    models["lstm_clean"]=fit_lstm(z,y,epochs,17,backend)
    print("Clean LSTM trained",flush=True)
    models["lstm_robust"]=fit_lstm(Xaug,yaug,epochs,17,backend)
    print("Robust LSTM trained",flush=True)
    def pred(name,m,z): return predict_lstm(m,z) if name.startswith("lstm") else predict(m,z)
    def evaluate(xs,ys,seed):
        return {name:{k:metrics(ys,pred(name,m,transform(corrupt(xs,s,k,seed),s))) for k in SCENARIOS} for name,m in models.items()}
    val=evaluate(vx,vy,3); winner=min(val,key=lambda n:np.mean([val[n][k]['rmse'] for k in SCENARIOS]))
    # Official endpoint targets are the original uncapped RUL, not training labels.
    raw_ty=te.sort_values(['unit','cycle']).groupby('unit').tail(1).set_index('unit').loc[ids,'rul'].to_numpy(dtype=float)
    test=evaluate(tx,raw_ty,4); capped_test=evaluate(tx,ty,4)
    # All candidates' test metrics are reported, but winner is locked by validation.
    report={'data_kind':'SYNTHETIC_SMOKE_ONLY' if smoke else 'NASA_FD001_OFFICIAL_SPLIT','target':'Training and validation RUL capped at 125; test targets uncapped, final observed cycle per engine; predictions capped at 125','train_units':list(map(int,a)),'validation_units':list(map(int,b)),'test_units':len(ids),'test_targets_above_cap':int((raw_ty>CAP).sum()),'validation':val,'test':test,'test_capped':capped_test,'selected_by_mean_validation_rmse':winner,'epochs':epochs,'keras_backend':backend,'tracking_enabled':not skip_tracking,'runtime_seconds':round(time.monotonic()-start,2),'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'torch':torch.__version__}}
    report['explainability']=reports(out,report,models['xgb_clean'],transform(vx,s),s,tr)
    save(out,winner,models[winner],s,report['data_kind'],backend)
    for name,m in models.items():
        dest=out/'models'/name;dest.mkdir(parents=True,exist_ok=True);save(dest,name,m,s,report['data_kind'],backend)
    rows=[]
    for scenario in SCENARIOS:
        corrupted=transform(corrupt(tx,s,scenario,4),s)
        for name,m in models.items():
            for unit,y_true,y_pred in zip(ids,raw_ty,pred(name,m,corrupted)):
                rows.append({'unit':int(unit),'scenario':scenario,'model':name,'true_rul':float(y_true),'predicted_rul':float(y_pred)})
    pd.DataFrame(rows).to_csv(out/'test_predictions.csv',index=False)
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    np.save(out/'sample.npy',tx[0]);
    if not skip_tracking: track(out,report,tracking_uri)
    print(json.dumps({'data_kind':report['data_kind'],'selected':winner,'test':test[winner]},indent=2));return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--out',default='runs/fd001');p.add_argument('--smoke',action='store_true');p.add_argument('--epochs',type=int,default=10);p.add_argument("--keras-backend",choices=["tensorflow","torch"],default="tensorflow");p.add_argument("--tracking-uri",default="sqlite:///mlflow.db");p.add_argument("--skip-tracking",action="store_true");a=p.parse_args()
    if a.epochs<1: p.error('epochs must be positive')
    run(a.data,a.out,a.smoke,a.epochs,a.keras_backend,a.tracking_uri,a.skip_tracking)
