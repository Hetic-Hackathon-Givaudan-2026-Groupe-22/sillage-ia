"""SILLAGE M3 — CNN 1D expérimental à M+1, comparaison alignée sur GT150.
Usage: python sillage_m3_cnn1d_gt150.py --input GT150.csv --baseline-predictions predictions_test.csv --out OUT
Never trains on test targets. Validation chooses training duration; test runs after refit on train+validation.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as exc:
    raise SystemExit("PyTorch absent : installer avec 'py -3.12 -m pip install torch'") from exc

SEED = 42
WINDOW = 24
TRAIN_END = pd.Timestamp("2024-10-01")
VAL_START = pd.Timestamp("2024-11-01")
VAL_END = pd.Timestamp("2025-10-01")
TEST_START = pd.Timestamp("2025-11-01")
TEST_END = pd.Timestamp("2026-10-01")

class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(6), nn.Flatten(),
            nn.Linear(32 * 6, 32), nn.ReLU(), nn.Linear(32, 1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_data(source):
    df = pd.read_csv(source, low_memory=False)
    required = {'topic_id','country_iso2','period_start','value','is_synthetic','data_status','normalization_scope_id'}
    if required - set(df):
        raise ValueError(f"Colonnes manquantes: {required - set(df)}")
    if df.is_synthetic.astype(str).str.lower().isin(('true','1','yes')).any():
        raise ValueError('Données synthétiques présentes : arrêter et auditer le dataset')
    if not df.data_status.eq('TECHNICAL_PASS_NOT_BUSINESS_VALIDATED').all():
        raise ValueError('Données non TECHNICAL_PASS dans ce fichier')
    df['date'] = pd.to_datetime(df.period_start)
    if not df.value.between(0,100).all() or df.value.isna().any():
        raise ValueError('Indices invalides')
    samples = []
    for (topic, country), group in df.groupby(['topic_id','country_iso2'], sort=True):
        g = group.sort_values('date')
        if g.date.duplicated().any():
            raise ValueError(f'Doublon pour {topic}/{country}')
        if g.normalization_scope_id.nunique() != 1:
            raise ValueError(f'Normalisations multiples pour {topic}/{country}')
        expected = pd.date_range(g.date.iloc[0],g.date.iloc[-1],freq='MS')
        if len(expected)!=len(g) or not np.array_equal(expected.values,g.date.to_numpy(dtype='datetime64[ns]')):
            raise ValueError(f'Série incomplète: {topic}/{country}')
        arr = g.value.to_numpy(dtype=np.float32)
        dates = g.date.to_numpy()
        for i in range(WINDOW, len(arr)):
            date = pd.Timestamp(dates[i])
            if date > TEST_END:
                continue
            samples.append((str(topic),str(country),date,arr[i-WINDOW:i]/100.0,arr[i]/100.0))
    if not samples:
        raise ValueError('Aucune fenêtre construite')
    meta = pd.DataFrame([(t,c,d) for t,c,d,_,_ in samples],columns=['topic_id','country_iso2','date'])
    X = np.stack([a for _,_,_,a,_ in samples])[:,None,:]
    y = np.array([v for *_,v in samples],dtype=np.float32)
    train = (meta.date<=TRAIN_END).to_numpy()
    val = meta.date.between(VAL_START,VAL_END).to_numpy()
    test = meta.date.between(TEST_START,TEST_END).to_numpy()
    return meta,X,y,train,val,test

def fit_one(model,X,y,indices,epochs,seed,lr=0.001):
    torch.manual_seed(seed)
    loader=DataLoader(TensorDataset(torch.from_numpy(X[indices]),torch.from_numpy(y[indices])),batch_size=256,shuffle=True)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    for epoch in range(epochs):
        model.train()
        for xb,yb in loader:
            opt.zero_grad()
            loss=nn.functional.mse_loss(model(xb),yb)
            loss.backward()
            opt.step()
    return model

def predict(model,X):
    model.eval()
    out=[]
    with torch.no_grad():
        for k in range(0,len(X),1024):
            out.append(model(torch.from_numpy(X[k:k+1024])).numpy())
    return np.clip(np.concatenate(out)*100,0,100)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True,type=Path)
    p.add_argument('--baseline-predictions',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--epochs',type=int,default=30)
    args=p.parse_args()
    if args.out.exists():
        raise SystemExit(f'Dossier existant (aucun écrasement): {args.out}')
    if args.epochs<2 or args.epochs>200:
        raise ValueError('--epochs doit être compris entre 2 et 200')
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    meta,X,y,tr,va,te=load_data(args.input)
    baseline=pd.read_csv(args.baseline_predictions,parse_dates=['date'])
    needed=['topic_id','country_iso2','date','value','validation_blend','last_value']
    if any(c not in baseline.columns for c in needed):
        raise ValueError(f'Colonnes nécessaires au benchmark: {needed}')
    if baseline.duplicated(['topic_id','country_iso2','date']).any():
        raise ValueError('Doublons de cibles dans la baseline')
    # Verify exact equality of evaluation targets BEFORE any training
    test_meta=meta.loc[te].copy().reset_index(drop=True)
    test_meta['value_gt150']=y[te]*100
    aligned=test_meta.merge(baseline, on=['topic_id','country_iso2','date'],how='outer',indicator=True,validate='one_to_one')
    if not aligned['_merge'].eq('both').all():
        raise ValueError('Dates ou séries de test différentes de la baseline; benchmark interdit')
    if not np.allclose(aligned.value_gt150,aligned.value,atol=1e-4):
        raise ValueError('Valeurs de test non identiques à la baseline')
    print(f'GT150: {len(meta)} fenêtres | train {tr.sum()} | validation {va.sum()} | test {te.sum()}')
    best_epoch,best_mae=None,float('inf')
    torch.manual_seed(SEED)
    model=CNN1D()
    train_loader=DataLoader(TensorDataset(torch.from_numpy(X[tr]),torch.from_numpy(y[tr])),batch_size=256,shuffle=True)
    opt=torch.optim.Adam(model.parameters(),lr=0.001)
    history=[]
    for epoch in range(1,args.epochs+1):
        model.train()
        for xb,yb in train_loader:
            opt.zero_grad()
            loss=nn.functional.mse_loss(model(xb),yb)
            loss.backward();opt.step()
        val_pred=predict(model,X[va])
        val_mae=float(np.mean(np.abs(val_pred-y[va]*100)))
        history.append({'epoch':epoch,'validation_MAE':val_mae})
        print(f'Epoch {epoch:02d} — MAE validation {val_mae:.4f}',flush=True)
        if val_mae<best_mae-1e-5:
            best_mae,best_epoch=val_mae,epoch
        if epoch-best_epoch>=6:
            break
    # Refit uses only train+validation targets; test has never influenced model selection.
    torch.manual_seed(SEED)
    final=CNN1D()
    fit_one(final,X,y,tr|va,best_epoch,SEED)
    test_pred=predict(final,X[te])
    preds=test_meta.copy()
    preds['cnn_1d']=test_pred
    comparison=preds.merge(baseline[['topic_id','country_iso2','date','validation_blend','last_value']],on=['topic_id','country_iso2','date'],validate='one_to_one')
    scored=[]
    for name in ['cnn_1d','validation_blend','last_value']:
        err=comparison[name]-comparison.value_gt150
        scored.append({'model':name,'n':len(err),'MAE':float(np.abs(err).mean()),'RMSE':float(np.sqrt(np.square(err).mean())),'bias':float(err.mean())})
    args.out.mkdir(parents=True)
    pd.DataFrame(history).to_csv(args.out/'cnn_training_history.csv',index=False)
    comparison.to_csv(args.out/'cnn_predictions_test_aligned.csv',index=False)
    pd.DataFrame(scored).sort_values('MAE').to_csv(args.out/'cnn_vs_baseline_test.csv',index=False)
    torch.save(final.state_dict(),args.out/'cnn_1d_state_dict.pt')
    summary={'model':'cnn_1d','forecast_horizon':1,'window_months':WINDOW,'train_end':str(TRAIN_END.date()),'validation_start':str(VAL_START.date()),'validation_end':str(VAL_END.date()),'test_start':str(TEST_START.date()),'test_end':str(TEST_END.date()),'best_epoch_selected_on_validation':best_epoch,'validation_mae_pre_refit':best_mae,'test_rows':int(te.sum()),'input_sha256':digest(args.input),'baseline_sha256':digest(args.baseline_predictions),'test_metrics':scored,'limitations':['Retrospective GT normalization may reflect future months','Evaluation is one-step ahead with previous actuals, not direct M+2/M+3','Only one holdout period','CNN uses 24-month windows; HGB uses engineered features']}
    (args.out/'cnn_manifest.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\n=== COMPARAISON TEST ===')
    print(pd.DataFrame(scored).sort_values('MAE').to_string(index=False,float_format=lambda z:f'{z:.4f}'))
    print('Fichiers:',args.out)

if __name__=='__main__':
    main()
