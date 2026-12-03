"""Local inference demo; not an operational aircraft safety system."""
import os, numpy as np
from functools import lru_cache
from artifacts import restore,infer_model
from pathlib import Path
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
from model import WINDOW,predict,transform
from data import SENSORS
@lru_cache(maxsize=2)
def cached_artifact(path,mtime):
    return restore(path)

app=FastAPI(title='Sensor reliability lab')
class Request(BaseModel):
    readings:list[dict[str,float|None]]
@app.get('/health')
def health():
    return {'artifact_present':Path(os.getenv('MODEL_PATH','runs/fd001/model.joblib')).is_file()}
@app.post('/predict')
def infer(req:Request):
    if len(req.readings)!=WINDOW: raise HTTPException(422,f'Exactly {WINDOW} chronological rows required')
    if any(set(row)!=set(SENSORS) for row in req.readings): raise HTTPException(422,'Every row must specify s1 through s21; null for missing sensors')
    path=Path(os.getenv('MODEL_PATH','runs/fd001/model.joblib'))
    if not path.is_file(): raise HTTPException(503,'Train model first')
    artifact=cached_artifact(str(path.resolve()),path.stat().st_mtime_ns); s=artifact['scaler']; x=np.array([[row[k] for k in SENSORS] for row in req.readings],dtype=np.float32)[None]
    if np.isinf(x).any(): raise HTTPException(422,'Infinite readings are invalid')
    active=x[...,s['active']]; missing=float(np.isnan(active).mean()); z=transform(x,s); n=int(s['active'].sum()); observed=~np.isnan(active)
    extreme=float((np.abs(z[...,:n][observed])>5).mean()) if observed.any() else 1.
    if missing>.2 or extreme>.2: return {'status':'REVIEW','rul_cycles':None,'missing_fraction':missing,'extreme_fraction':extreme,'data_kind':artifact['data_kind']}
    return {'status':'ESTIMATE_ONLY','rul_cycles':float(infer_model(artifact,z)[0]),'model':artifact['model_name'],'missing_fraction':missing,'extreme_fraction':extreme,'data_kind':artifact['data_kind']}
