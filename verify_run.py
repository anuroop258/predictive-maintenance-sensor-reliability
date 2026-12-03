"""Independent check of exported endpoint predictions, serialization and API."""
import os,json,sys,hashlib,importlib.metadata as im
from pathlib import Path
import numpy as np,pandas as pd
from data import load,SENSORS,MD5
from model import windows,transform,corrupt,CAP
from train import metrics,SCENARIOS
from artifacts import restore,infer_model
from fastapi.testclient import TestClient
from api import app
out=Path(sys.argv[1] if len(sys.argv)>1 else 'runs/fd001')
report=json.loads((out/'metrics.json').read_text())
os.environ['KERAS_BACKEND']=report['keras_backend'];os.environ['MODEL_PATH']=str((out/'model.joblib').resolve())
tr,te=load('data');x,_,ids=windows(te,True)
truth=te.groupby('unit').tail(1).set_index('unit').loc[ids,'rul'].to_numpy()
pred=pd.read_csv(out/'test_predictions.csv'); assert len(pred)==2700
assert not pred.duplicated(['model','scenario','unit']).any()
assert np.isfinite(pred.predicted_rul).all() and pred.predicted_rul.between(0,CAP).all()
assert len(report['train_units'])==75 and len(report['validation_units'])==25 and not set(report['train_units'])&set(report['validation_units'])
assert report['selected_by_mean_validation_rmse']==min(report['validation'],key=lambda n:np.mean([report['validation'][n][k]['rmse'] for k in SCENARIOS]))
maxerr=0.
for name in report['test']:
    a=restore(out/'models'/name/'model.joblib')
    for k in SCENARIOS:
        rows=pred[(pred.model==name)&(pred.scenario==k)].set_index('unit').loc[ids]
        np.testing.assert_allclose(rows.true_rul,truth)
        p=infer_model(a,transform(corrupt(x,a['scaler'],k,4),a['scaler']))
        np.testing.assert_allclose(p,rows.predicted_rul,atol=1e-4,rtol=1e-5)
        maxerr=max(maxerr,float(np.max(np.abs(p-rows.predicted_rul))))
        for key,val in metrics(truth,rows.predicted_rul.to_numpy()).items():
            assert np.isclose(val,report['test'][name][k][key],rtol=1e-6)
client=TestClient(app)
assert client.get('/health').json()['artifact_present']
readings=[dict(zip(SENSORS,map(float,row))) for row in x[0]]
clean=client.post('/predict',json={'readings':readings}); assert clean.status_code==200
missing=client.post('/predict',json={'readings':[{s:None for s in SENSORS} for _ in range(20)]});assert missing.status_code==200 and missing.json()['status']=='REVIEW'
invalid=client.post('/predict',json={'readings':[]});assert invalid.status_code==422
# Paired engine bootstrap for augmentation differences; negative = robust improvement.
rng=np.random.default_rng(17);idx=rng.integers(0,100,size=(10000,100)); comparisons=[]
for name in ['cnn','xgb','lstm']:
    for k in SCENARIOS:
        errors=[]
        for variant in ['clean','robust']:
            rows=pred[(pred.model==name+'_'+variant)&(pred.scenario==k)].set_index('unit').loc[ids]
            errors.append((rows.predicted_rul.to_numpy()-truth)**2)
        delta=np.sqrt(errors[1][idx].mean(1))-np.sqrt(errors[0][idx].mean(1))
        comparisons.append({'family':name,'scenario':k,'delta_rmse_robust_minus_clean':float(np.sqrt(errors[1].mean())-np.sqrt(errors[0].mean())), 'bootstrap_ci95_low':float(np.quantile(delta,.025)),'bootstrap_ci95_high':float(np.quantile(delta,.975))})
pd.DataFrame(comparisons).to_csv(out/'paired_bootstrap.csv',index=False)
audit={'prediction_rows_verified':len(pred),'all_nine_saved_models_reloaded':True,'max_roundtrip_abs_error':maxerr,'test_metrics_recomputed':True,'selection_rule_verified':True,'api_clean':clean.json(),'api_missing':missing.json(),'api_invalid_status':invalid.status_code,'publisher_expected_md5':MD5,'source_file_sha256':{f:hashlib.sha256((Path('data')/f).read_bytes()).hexdigest() for f in ['train_FD001.txt','test_FD001.txt','RUL_FD001.txt']},'packages':{p:im.version(p) for p in ['numpy','pandas','scikit-learn','torch','keras','xgboost','shap','matplotlib','seaborn','fastapi','pytest','joblib','httpx']},'bootstrap_limitations':'Pointwise paired bootstrap across the same 100 test engines, fixed fitted models and corruption realization; no multiple-comparison adjustment, training-seed or corruption-seed variation.'}
(out/'audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2))
