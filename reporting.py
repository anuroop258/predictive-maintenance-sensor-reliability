import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from data import SENSORS
from model import features

def reports(out,report,model,vz,s,tr):
    import shap
    table=pd.DataFrame([{'model':m,'scenario':k,**v} for m,ks in report['test'].items() for k,v in ks.items()]);table.to_csv(out/'test_metrics.csv',index=False)
    pd.DataFrame([{'model':m,'scenario':k,**v} for m,ks in report['test_capped'].items() for k,v in ks.items()]).to_csv(out/'test_metrics_capped.csv',index=False)
    fig,ax=plt.subplots(figsize=(11,5));sns.barplot(data=table,x='model',y='rmse',hue='scenario',ax=ax);ax.tick_params(axis='x',rotation=25);ax.set_title(report['data_kind']+' | uncapped test RUL RMSE');fig.tight_layout();fig.savefig(out/'comparison.png',dpi=140);plt.close(fig)
    names=[SENSORS[i] for i in np.flatnonzero(s['active'])];channels=names+[n+'_missing' for n in names];labels=[f'{stat}_{n}' for stat in ['last','mean','std','slope'] for n in channels]
    x=features(vz);expl=shap.TreeExplainer(model);values=expl.shap_values(x);raw=model.predict(x);recon=values.sum(1)+float(np.asarray(expl.expected_value).item())
    if not np.allclose(raw,recon,rtol=1e-4,atol=1e-3): raise ValueError('SHAP additivity failed')
    imp=pd.DataFrame({'feature':labels,'mean_abs_shap':np.abs(values).mean(0)}).sort_values('mean_abs_shap',ascending=False);imp.to_csv(out/'xgb_shap_validation.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,5));ax.barh(imp.head(12).feature.iloc[::-1],imp.head(12).mean_abs_shap.iloc[::-1]);ax.set_title('XGBoost validation SHAP (raw predictions)');fig.tight_layout();fig.savefig(out/'shap.png',dpi=140);plt.close(fig)
    fig,ax=plt.subplots();ax.hist(tr.groupby('unit').cycle.max(),bins=10);ax.set(xlabel='Training lifetime (cycles)',title='Training-engine lifetime distribution');fig.tight_layout();fig.savefig(out/'eda.png',dpi=140);plt.close(fig)
    return {'shap_max_additivity_error':float(np.max(np.abs(raw-recon))),'explained_model':'xgb_clean','explained_split':'validation'}

def track(out,report,uri):
    import mlflow
    mlflow.set_tracking_uri(uri);mlflow.set_experiment('sensor-reliability')
    for name in report['validation']:
        with mlflow.start_run(run_name=name):
            mlflow.log_params({'model':name,'data_kind':report['data_kind'],'epochs':report['epochs'],'keras_backend':report['keras_backend'],'selected':name==report['selected_by_mean_validation_rmse'],'seed':17})
            for split in ['validation','test']:
                for k,vs in report[split][name].items(): mlflow.log_metrics({f'{split}_{k}_{metric}':val for metric,val in vs.items()})
            mlflow.log_artifact(str(out/'metrics.json'))
            if name==report['selected_by_mean_validation_rmse']:
                for p in out.iterdir():
                    if p.is_file() and p.name!='metrics.json': mlflow.log_artifact(str(p))
