from pathlib import Path
import joblib,torch
from model import CNN,predict

def save(out,name,m,s,data_kind,backend):
    out=Path(out);a={'model_name':name,'scaler':s,'data_kind':data_kind}
    if name.startswith('lstm'):
        m.save(out/'model.keras');a.update(kind='keras',file='model.keras',backend=backend)
    elif name.startswith('cnn'):
        torch.save(m.state_dict(),out/'model.pt');a.update(kind='torch',file='model.pt')
    else: a.update(kind='sklearn',model=m)
    joblib.dump(a,out/'model.joblib')

def restore(path):
    path=Path(path);a=joblib.load(path)
    if a.get('kind')=='keras':
        from deep import keras_module
        a['model']=keras_module(a['backend']).models.load_model(path.parent/a['file'],compile=False)
    elif a.get('kind')=='torch':
        m=CNN(int(a['scaler']['active'].sum())*2);m.load_state_dict(torch.load(path.parent/a['file'],map_location='cpu',weights_only=True));a['model']=m.eval()
    return a

def infer_model(a,z):
    if a.get('kind')=='keras':
        from deep import predict_lstm
        return predict_lstm(a['model'],z)
    return predict(a['model'],z)
