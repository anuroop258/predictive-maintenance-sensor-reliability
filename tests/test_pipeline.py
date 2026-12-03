import numpy as np
from data import fixture
from train import split,metrics
from model import windows,fit_scaler,transform,corrupt,features

def test_engine_split_and_windows():
    tr,te=fixture(); a,b,ids1,ids2=split(tr)
    assert not set(ids1)&set(ids2)
    x,y,ids=windows(a); tx,ty,tids=windows(te,True)
    assert x.shape[1:]==(20,21) and len(tx)==len(set(tids))
    assert np.all(y>=0) and np.all(ty>=0)
    first=a[a.unit==ids[0]].iloc[0];assert np.allclose(x[0,0],x[0,-1])
    assert y[0]==min(first.rul,125)

def test_corruption_and_imputation():
    tr,_=fixture(); x,_,_=windows(tr,True); s=fit_scaler(x)
    original=x.copy();bad=corrupt(x,s,'dropout'); biased=corrupt(x,s,'bias')
    assert np.array_equal(x,original) and np.isnan(bad).any() and not np.allclose(biased,x)
    assert np.isfinite(features(transform(bad,s))).all()
    assert transform(bad,s)[...,s['active'].sum():].sum()>0

def test_metric_perfect():
    assert metrics(np.array([1.,2.]),np.array([1.,2.]))['rmse']==0

def test_inference_and_abstention(tmp_path,monkeypatch):
    import joblib
    from sklearn.dummy import DummyRegressor
    from api import infer,Request
    from data import SENSORS
    tr,_=fixture(); x,y,_=windows(tr,True); s=fit_scaler(x)
    m=DummyRegressor().fit(features(transform(x,s)),y)
    path=tmp_path/'model.joblib';joblib.dump({'model':m,'scaler':s,'model_name':'dummy','data_kind':'SYNTHETIC_SMOKE_ONLY'},path)
    monkeypatch.setenv('MODEL_PATH',str(path))
    rows=[dict(zip(SENSORS,map(float,row))) for row in x[0]]
    assert infer(Request(readings=rows))['status']=='ESTIMATE_ONLY'
    assert infer(Request(readings=[{k:None for k in SENSORS} for _ in range(20)]))['status']=='REVIEW'

def test_native_model_roundtrip(tmp_path):
    from artifacts import save,restore,infer_model
    from model import fit_cnn,predict
    import torch
    torch.set_num_threads(2)
    tr,_=fixture();x,y,_=windows(tr,True);s=fit_scaler(x);z=transform(x,s)
    m=fit_cnn(z,y,1,17);save(tmp_path,'cnn_clean',m,s,'SYNTHETIC_SMOKE_ONLY','torch')
    np.testing.assert_allclose(infer_model(restore(tmp_path/'model.joblib'),z),predict(m,z),atol=1e-6)

def test_keras_model_roundtrip(tmp_path):
    import os,importlib.util,pytest
    backend=os.getenv('KERAS_BACKEND','tensorflow')
    if importlib.util.find_spec(backend) is None: pytest.skip(f'{backend} unavailable')
    from deep import fit_lstm,predict_lstm
    from artifacts import save,restore,infer_model
    tr,_=fixture();x,y,_=windows(tr,True);s=fit_scaler(x);z=transform(x,s)
    m=fit_lstm(z,y,1,17,backend);save(tmp_path,'lstm_clean',m,s,'SYNTHETIC_SMOKE_ONLY',backend)
    np.testing.assert_allclose(infer_model(restore(tmp_path/'model.joblib'),z),predict_lstm(m,z),atol=1e-5)


def test_uncapped_nasa_score():
    y=np.array([145.,100.]); p=np.array([125.,110.])
    result=metrics(y,p)
    assert np.isclose(result['rmse'],np.sqrt(250))
    assert np.isclose(result['nasa_asymmetric_score'],np.expm1(20/13)+np.expm1(10/10))


def test_constant_sensor_numerical_stability():
    x=np.full((1000,20,21),518.67,dtype=np.float32)
    x[:,:,1]=np.arange(20)[None,:]
    s=fit_scaler(x)
    assert s['active'].sum()==1 and s['active'][1]
