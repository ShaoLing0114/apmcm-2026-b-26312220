"""记录进程与历史光谱的连续核回归，特征只使用当前及过去。"""
import numpy as np
from sklearn.preprocessing import StandardScaler,SplineTransformer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge

ALPHAS=[.1,1.,10.]
MODES=['direct','residual']
CONFIGS=[(mode,alpha) for mode in MODES for alpha in ALPHAS]
# 时间只作为联合输入，不按固定炉程曲线直接混入预测。
TAUS=[0.,2.,4.]
FALLBACK=CONFIGS.index(('direct',1.))
WARMUP_POLICY=dict(modes=['direct','direct'],alphas=[1.,1.],taus=[2.,4.])

def smooth(values,tau,state=None):
    """常数时间常数的递推，tau 可为标量或按气体的一维数组。"""
    a=.5/(.5+np.asarray(tau));out=np.empty_like(values)
    previous=None if state is None else np.asarray(state).copy()
    for i,value in enumerate(values):
        previous=value.copy() if previous is None else a*value+(1-a)*previous
        out[i]=previous
    return out,previous

def smooth_frames(values,taus,state=None):
    """逐帧时间常数的递推，taus 形状为 (帧数,) 或 (帧数,2)。"""
    taus=np.asarray(taus,dtype=float);out=np.empty_like(values)
    previous=None if state is None else np.asarray(state).copy()
    for i,value in enumerate(values):
        a=.5/(.5+taus[i])
        previous=value.copy() if previous is None else a*value+(1-a)*previous
        out[i]=previous
    return out,previous

def stage_features(base,start_index=0,state=None):
    """base 为 34 维逐帧光谱特征；记录首帧的时间为零。"""
    if state is None:fast=slow=None;integral=np.zeros(16);initial_sum=0.;initial_count=0;initial_bands=np.zeros(16)
    else:
        fast,slow,integral=[x.copy() for x in state[:3]]
        initial_sum,initial_count=state[3:5];initial_bands=state[5].copy()
    ten,fast=smooth(base,10,fast);thirty,slow=smooth(base,30,slow)
    dose=integral[None,:]+np.cumsum(base[:,:16],axis=0)*.5/500
    time=(start_index+np.arange(len(base)))*.5/500
    initial=[];profiles=[]
    for row in base:
        if initial_count<20:
            initial_sum+=row[32];initial_count+=1;initial_bands+=row[:16]
        initial.append(initial_sum/initial_count);profiles.append(initial_bands/initial_count)
    x=np.c_[time,ten[:,:16],ten[:,32:34],thirty[:,:16],dose,initial,profiles]
    return x,(fast,slow,dose[-1],initial_sum,initial_count,initial_bands)

def fit_models(train):
    xx=[];yy=[];ww=[]
    for h in train:
        idx=np.flatnonzero(np.isfinite(h['y']).all(axis=(1,2)))[::4]
        xx.append(h['stage_x'][idx]);yy.append(h['y'][idx].reshape(-1,10))
        ww.append(np.full(len(idx),1/len(idx)))
    x=np.vstack(xx)[:,:51];y=np.vstack(yy);w=np.concatenate(ww);w*=len(w)/w.sum()
    scaler=StandardScaler().fit(x);x=scaler.transform(x)
    spline=SplineTransformer(n_knots=10,degree=3,extrapolation='linear')
    time_design=spline.fit_transform(x[:,:1])
    time_model=Ridge(alpha=10.).fit(time_design,y,sample_weight=w)
    kernel=Nystroem(kernel='rbf',gamma=.02,n_components=160,random_state=42)
    design=kernel.fit_transform(x)
    trend=time_model.predict(time_design)
    models=[Ridge(alpha=a).fit(design,y if mode=='direct' else y-trend,sample_weight=w)
            for mode,a in CONFIGS]
    initial_levels=[h['stage_x'][19,51] for h in train]
    return dict(scaler=scaler,spline=spline,time_model=time_model,kernel=kernel,models=models,
                initial_bounds=[min(initial_levels),max(initial_levels)])

def components(bundle,x):
    eligible=(x[:,0]>=9.5/500)&(x[:,51]>=bundle['initial_bounds'][0])&(x[:,51]<=bundle['initial_bounds'][1])
    x=bundle['scaler'].transform(x[:,:51])
    trend=bundle['time_model'].predict(bundle['spline'].transform(x[:,:1]))
    phase=np.maximum(0,trend).reshape(-1,5,2)
    design=bundle['kernel'].transform(x)
    fallback=bundle['models'][FALLBACK].predict(design)
    optical=[np.maximum(0,np.where(eligible[:,None],m.predict(design)+trend,fallback)
                      if mode=='residual' else m.predict(design)).reshape(-1,5,2)
             for m,(mode,_) in zip(bundle['models'],CONFIGS)]
    return phase,optical

def mixed(phase,optical,policy):
    raw=np.empty_like(phase)
    for g in range(2):
        a=CONFIGS.index((policy['modes'][g],policy['alphas'][g]))
        raw[:,:,g]=optical[a][:,:,g]
    return raw

def signature(x):
    bands=np.asarray(x)[52:68]
    return np.r_[bands.mean(),bands-bands.mean()]

def make_bank(records,outer):
    rows=[]
    for g,gas in enumerate(['CO2','CO']):
        for ai,(mode,alpha) in enumerate(CONFIGS):
            for tau in TAUS:
                losses=[]
                for h,phase,optical in records:
                    values=optical[ai].copy()
                    values[:19]=optical[FALLBACK][:19]
                    first,last=smooth(values[:19],WARMUP_POLICY['taus'])
                    tail,_=smooth(values[19:],tau,last)
                    pred=np.concatenate([first,tail])
                    valid=np.isfinite(h['y']).all(axis=(1,2));y=h['y'][valid,:,g]
                    losses.append(float(np.mean(np.sqrt(np.mean((pred[valid,:,g]-y)**2,axis=0))/np.maximum(y.std(axis=0),1))))
                rows.append(dict(outer_test=outer,gas=gas,mode=mode,alpha=alpha,tau_s=tau,
                                 per_heat_losses=losses))
    return dict(rows=rows,heats=[h['number'] for h,_,_ in records],
                signatures=[signature(h['stage_x'][19]).tolist() for h,_,_ in records])

def source_weights(bank,target=None):
    n=len(bank['heats'])
    if target is None:return np.full(n,1/n)
    s=np.asarray(bank['signatures']);center=s.mean(axis=0)
    brightness_scale=max(float(s[:,0].std()),.1)
    shape_scale=max(float(np.sqrt(np.mean((s[:,1:]-center[1:])**2))),.03)
    scaled=np.c_[s[:,0]/brightness_scale,s[:,1:]/(shape_scale*4)]
    query=np.r_[target[0]/brightness_scale,target[1:]/(shape_scale*4)]
    pair=np.sqrt(np.sum((scaled[:,None]-scaled[None,:])**2,axis=2))
    bandwidth=max(float(np.median(pair[np.triu_indices(n,1)])),.1)
    distance=np.sum((scaled-query)**2,axis=1)
    log_weight=-distance/(2*(.75*bandwidth)**2)
    kernel=np.exp(log_weight-log_weight.max());kernel/=kernel.sum()
    return .5/n+.5*kernel

def choose(bank,target=None):
    weights=source_weights(bank,target)
    policy=dict(alphas=[],taus=[],modes=[])
    scored=[]
    for gas in ['CO2','CO']:
        rows=[]
        for r in bank['rows']:
            if r['gas']!=gas:continue
            row={k:v for k,v in r.items() if k!='per_heat_losses'}
            row['inner_NRMSE']=float(np.dot(weights,r['per_heat_losses']))
            rows.append(row);scored.append(row)
        best=min(rows,key=lambda r:(r['inner_NRMSE'],r['tau_s'],-r['alpha'],r['mode']))
        policy['alphas'].append(best['alpha']);policy['taus'].append(best['tau_s']);policy['modes'].append(best['mode'])
    return policy,scored,weights

def predict_sequence(bundle,x,start_index=0,state=None,adaptive=True):
    phase,optical=components(bundle,x)
    global_policy=WARMUP_POLICY
    raw=mixed(phase,optical,global_policy)
    taus=np.tile(global_policy['taus'],(len(x),1))
    local_policy=global_policy
    ready=max(0,19-start_index)
    if ready<len(x):
        local_policy=choose(bundle['selection_bank'],signature(x[ready]))[0] if adaptive else bundle['global_policy']
        local_raw=mixed(phase,optical,local_policy)
        raw[ready:]=local_raw[ready:];taus[ready:]=local_policy['taus']
    result,previous=smooth_frames(raw,taus,state)
    return result,raw,taus,previous,local_policy

