"""记录进程与历史光谱的连续核回归，特征只使用当前及过去。"""
import numpy as np
from sklearn.preprocessing import StandardScaler,SplineTransformer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge

ALPHAS=[.1,1.,10.,100.]
MODES=['direct','residual']
CONFIGS=[(mode,alpha) for mode in MODES for alpha in ALPHAS]
# 时间只作为联合输入，不按固定炉程曲线直接混入预测。
WEIGHTS=[1.]
TAUS=[0.,2.,4.]

def smooth(values,tau,state=None):
    a=.5/(.5+np.asarray(tau));out=np.empty_like(values)
    previous=None if state is None else np.asarray(state).copy()
    for i,value in enumerate(values):
        previous=value.copy() if previous is None else a*value+(1-a)*previous
        out[i]=previous
    return out,previous

def stage_features(base,start_index=0,state=None):
    """base 为 34 维逐帧光谱特征；记录首帧的时间为零。"""
    if state is None:fast=slow=None;integral=np.zeros(16);initial_sum=0.;initial_count=0
    else:
        fast,slow,integral=[x.copy() for x in state[:3]]
        initial_sum,initial_count=state[3:]
    ten,fast=smooth(base,10,fast);thirty,slow=smooth(base,30,slow)
    dose=integral[None,:]+np.cumsum(base[:,:16],axis=0)*.5/500
    time=(start_index+np.arange(len(base)))*.5/500
    initial=[]
    for row in base:
        if initial_count<20:initial_sum+=row[32];initial_count+=1
        initial.append(initial_sum/initial_count)
    x=np.c_[time,ten[:,:16],ten[:,32:34],thirty[:,:16],dose,initial]
    return x,(fast,slow,dose[-1],initial_sum,initial_count)

def fit_models(train):
    xx=[];yy=[];ww=[]
    for h in train:
        idx=np.flatnonzero(np.isfinite(h['y']).all(axis=(1,2)))[::4]
        xx.append(h['stage_x'][idx]);yy.append(h['y'][idx].reshape(-1,10))
        ww.append(np.full(len(idx),1/len(idx)))
    x=np.vstack(xx)[:,:51];y=np.vstack(yy);w=np.concatenate(ww);w*=len(w)/w.sum()
    scaler=StandardScaler().fit(x);x=scaler.transform(x)
    spline=SplineTransformer(n_knots=7,degree=3,extrapolation='linear')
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
    fallback=bundle['models'][CONFIGS.index(('direct',1.))].predict(design)
    optical=[np.maximum(0,np.where(eligible[:,None],m.predict(design)+trend,fallback)
                      if mode=='residual' else m.predict(design)).reshape(-1,5,2)
             for m,(mode,_) in zip(bundle['models'],CONFIGS)]
    return phase,optical

def mixed(phase,optical,policy):
    raw=np.empty_like(phase)
    for g in range(2):
        weight=policy['weights'][g];a=CONFIGS.index((policy['modes'][g],policy['alphas'][g]))
        raw[:,:,g]=(1-weight)*phase[:,:,g]+weight*optical[a][:,:,g]
    return raw

def select(records,outer):
    rows=[];policy=dict(weights=[],alphas=[],taus=[],modes=[])
    for g,gas in enumerate(['CO2','CO']):
        candidates=[]
        for ai,(mode,alpha) in enumerate(CONFIGS):
            for weight in WEIGHTS:
                for tau in TAUS:
                    losses=[]
                    for h,phase,optical in records:
                        raw=(1-weight)*phase+weight*optical[ai]
                        pred,_=smooth(raw,tau)
                        valid=np.isfinite(h['y']).all(axis=(1,2));y=h['y'][valid,:,g]
                        losses.append(np.mean(np.sqrt(np.mean((pred[valid,:,g]-y)**2,axis=0))/np.maximum(y.std(axis=0),1)))
                    loss=float(np.mean(losses));candidates.append((loss,tau,weight,-alpha,mode,alpha))
                    rows.append(dict(outer_test=outer,gas=gas,mode=mode,alpha=alpha,optical_weight=weight,tau_s=tau,inner_NRMSE=loss))
        _,tau,weight,_,mode,alpha=min(candidates)
        policy['weights'].append(weight);policy['alphas'].append(alpha);policy['taus'].append(tau);policy['modes'].append(mode)
    return policy,rows
