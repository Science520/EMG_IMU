"""Offline within-participant mechanical decoding, leave one entire round out."""
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from process import OUT,ROOT,IDS
from mechanics import FORCE,sample

def design(sid,features,profiles):
    sources={'P1':'*1028*/results/mechanical_force*gz','P2':'*1111*/results/force_imu_S*gz',
             'P3':'*1111*/results/force_imu_C*gz'}
    path=next((ROOT/'IMU').glob(sources[sid])) if sid in sources else OUT/('force_imu_P4_PROVISIONAL.csv.gz' if sid=='P4' else 'force_P5.csv.gz')
    data=pd.read_csv(path,low_memory=False)
    motion=[c for c in data if c.endswith(('_acc_x','_acc_y','_acc_z','_gyr_x','_gyr_y','_gyr_z'))]
    columns=FORCE+motion
    startcode=next(k for k,v in IDS.items() if v==sid)
    folder=next((ROOT/'EMG').glob(f'*-{startcode}-*'))
    origin=json.loads((folder/'session.json').read_text())['start_host_s']
    frames=[]
    for (trial,direction),g in features.groupby(['trial','direction']):
        start,end=g.iloc[0][['start_host_s','end_host_s']]
        time=np.linspace(start,end,101)[1:-1]
        x=sample(data.pc_time_s.to_numpy(),data[columns].to_numpy(),time-origin)
        frame=pd.DataFrame(x,columns=columns)
        frame['host_s']=time
        frame['trial']=trial
        frame['direction']=direction
        curves=profiles[(profiles.trial==trial)&(profiles.direction==direction)]
        for _,row in curves.iterrows():
            frame[f'CH{row.channel}']=row.iloc[4:].to_numpy(dtype=float)[1:-1]
        frames.append(frame)
    df=pd.concat(frames,ignore_index=True)
    df.to_csv(OUT/f'{sid}_paired.csv.gz',index=False)
    return df,motion


def fit(subject,data,motion):
    models={'force':FORCE}
    if motion: models.update(imu=motion,fusion=FORCE+motion)
    records=[]
    for ch in range(1,17):
        y=f'CH{ch}'
        if y not in data: continue
        d=data.dropna(subset=[y,*FORCE,*motion])
        for trial in sorted(d.trial.unique()):
            train=d[d.trial!=trial]
            if train.trial.nunique()<2: continue
            test=d[d.trial==trial]
            for name,cols in models.items():
                model=make_pipeline(StandardScaler(),Ridge(alpha=10))
                model.fit(train[cols],train[y])
                pred=model.predict(test[cols])
                for direct,g in test.assign(pred=pred).groupby('direction'):
                    if len(g)<20: continue
                    records.append(dict(subject=subject,channel=ch,trial=trial,direction=direct,model=name,
                        n=len(g),sse=np.sum((g[y]-g.pred)**2),baseline_sse=np.sum((g[y]-train[y].mean())**2),
                        sum_y=g[y].sum(),sum_y2=(g[y]**2).sum(),r2_within_shift=r2_score(g[y],g.pred)))
    return records


if __name__=='__main__':
    f=pd.read_csv(OUT/'features.csv').query('exclude.isna()',engine='python')
    w=pd.read_csv(OUT/'profiles.csv.gz')
    records=[]
    for sid,g in f.groupby('subject'):
        d,m=design(sid,g,w[w.subject==sid]);r=fit(sid,d,m); records.extend(r)
        print(sid,len(m),'motion features;',len(r),'scored trial-channel-models',flush=True)
    scores=pd.DataFrame(records)
    scores.to_csv(OUT/'rq2_folds.csv',index=False)
    for keys,filename in [(['subject','channel','model'],'rq2_channels'),(['subject','direction','channel','model'],'rq2_directions')]:
        totals=scores.groupby(keys)[['n','sse','baseline_sse','sum_y','sum_y2']].sum()
        totals['r2_oof']=1-totals.sse/(totals.sum_y2-totals.sum_y**2/totals.n)
        totals['skill_vs_train_mean']=1-totals.sse/totals.baseline_sse
        totals['rmse_mV']=np.sqrt(totals.sse/totals.n)
        totals.to_csv(OUT/(filename+'.csv'))
    print(pd.read_csv(OUT/'rq2_channels.csv').pivot_table(index='subject',columns='model',values='r2_oof',aggfunc='median'))
