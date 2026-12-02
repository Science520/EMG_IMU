"""Clean November DOT exports and place eligible motion samples on the PC clock."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from process import ROOT, OUT

AXES=[f'{sensor}_{axis}' for sensor in ('Acc','Gyr') for axis in 'XYZ']
FORCE=['force_left_N','force_right_N']

def force(folder):
    origin=json.loads((folder/'session.json').read_text())['start_host_s']
    rows=[]
    for line in open(folder/'events.jsonl'):
        event=json.loads(line)
        if event['type']=='force_pair':
            assert [event.get(f'device_{i}_id') for i in (1,2)]==['left','right']
            rows.append([event['host_s']-origin,*[event[f'device_{i}_fz'] if event.get(f'device_{i}_foot_valid') and event.get('force_valid') else np.nan for i in (1,2)]])
    return pd.DataFrame(rows,columns=['pc_time_s',*FORCE]),origin


def dots():
    records=[]
    long={}
    for file in sorted((ROOT/'IMU').glob('20261125*/*/*.csv')):
        sid=file.stem.split('_')[-3][-4:]
        group=file.stem.split('_')[-1]
        d=pd.read_csv(file,usecols=['PacketCounter','SampleTimeFine',*AXES])
        delta=np.diff(d.SampleTimeFine.to_numpy(dtype='int64'))%2**32
        elapsed=np.r_[0,np.cumsum(delta)*1e-6][:len(d)]
        x=d[AXES].to_numpy(dtype=float)
        valid=np.isfinite(x).all(axis=1)&(x!=0).any(axis=1)
        records.append(dict(file=file.name,segment=group,sensor=sid,samples=len(d),valid=valid.sum(),
                            gaps=int((delta>21000).sum()),packet_jumps=int((np.diff(d.PacketCounter)%65536!=1).sum()),
                            duration_s=elapsed[-1] if len(d) else 0))
        if group=='103954':
            x[~valid]=np.nan
            native=pd.DataFrame(x,columns=AXES)
            native.insert(0,'elapsed_s',elapsed)
            native.to_csv(OUT/f'P4_DOT_{sid}.csv.gz',index=False)
            long[sid]=native
    pd.DataFrame(records).to_csv(OUT/'nov25_dot_qc.csv',index=False)
    return long


def sample(t,x,query,max_gap=.051):
    """Linear interpolation only between valid, nearby source observations."""
    j=np.searchsorted(t,query).clip(1,len(t)-1)
    gap=t[j]-t[j-1]
    w=(query-t[j-1])/np.maximum(gap,1e-12)
    y=x[j-1]*(1-w[:,None])+x[j]*w[:,None]
    y[(query<t[0])|(query>t[-1])|(gap>max_gap)|(gap<=0)]=np.nan
    return y


def sync(dots,forces,onsets):
    # File starts 83 s before PC recording by wall clock. Search +/-30 s.
    grid=np.arange(0,forces.pc_time_s.max(),.02)
    f=sample(forces.pc_time_s.to_numpy(),forces[FORCE].to_numpy(),grid)
    total=pd.Series(f[:,1]).interpolate(limit=4,limit_area='inside').to_numpy()  # Short contact gaps only for stomp synchronization.
    impulse=np.maximum(0,np.gradient(gaussian_filter1d(total,1),.02))
    offsets=np.arange(-113,-53,.02)
    scores=[]
    for trial,onset in enumerate(onsets,1):
        q=np.arange(onset+.25,onset+5.8,.02)
        ref=np.interp(q,grid,impulse)
        for sid,d in dots.items():
            motion=np.abs(np.linalg.norm(d[AXES[:3]],axis=1)-9.81)
            block=np.interp(q[None,:]-offsets[:,None],d.elapsed_s,motion)
            ok=np.isfinite(ref)
            if ok.sum()<len(q)*.65: continue
            a=block[:,ok]; a=a-a.mean(axis=1,keepdims=True)
            b=ref[ok]-ref[ok].mean()
            r=(a@b)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b)+1e-12)
            scores.append(pd.DataFrame(dict(trial=trial,sensor=sid,offset=offsets,r=r)))
    allscores=pd.concat(scores).groupby(['trial','offset']).r.median().unstack()
    avg=allscores.mean()
    beta=avg.idxmax()
    audit=pd.DataFrame({'trial_best_s':allscores.idxmax(axis=1),'r_at_shared_offset':allscores[beta],
                        'heldout_offset_s':[allscores.drop(i).mean().idxmax() for i in allscores.index]})
    audit['offset_s']=beta
    audit.to_csv(OUT/'P4_sync.csv')
    print(audit,flush=True)
    if len(audit)!=4 or (audit.heldout_offset_s-beta).abs().max()>.30 or audit.r_at_shared_offset.median()<.35:
        raise ValueError('Stomp offset lacks independent round support')
    return beta


if __name__=='__main__':
    d=dots()
    folder=next((ROOT/'EMG').glob('*-104117-*'))
    f,origin=force(folder)
    trials=pd.read_csv(folder/'trials.csv')
    beta=sync(d,f,trials.loc[trials.phase_id=='oneset','issued_host_s']-origin)
    for sid,v in sorted(d.items()):
        x=sample(v.elapsed_s.to_numpy()+beta,v[AXES].to_numpy(),f.pc_time_s.to_numpy())
        for j,name in enumerate(AXES):
            f[sid+'_'+name.lower()]=x[:,j]
    f.to_csv(OUT/'force_imu_P4_PROVISIONAL.csv.gz',index=False)
    folder=next((ROOT/'EMG').glob('*-113654-*'))
    force(folder)[0].to_csv(OUT/'force_P5.csv.gz',index=False)
    print('Saved paired P4 mechanics and P5 force',flush=True)
