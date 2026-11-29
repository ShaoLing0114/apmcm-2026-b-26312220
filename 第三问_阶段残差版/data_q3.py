"""前两问数据读取与因果光谱特征。"""
from pathlib import Path
import io, json, hashlib, zipfile
import numpy as np
import pandas as pd
from scipy.interpolate import PPoly
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / '结果'
HORIZONS = np.array([0., 10., 20., 30., 40.])
GASES = ['CO2', 'CO']

def read_zip(name):
    path = ROOT / name / '结果'
    if not path.is_dir():
        raise FileNotFoundError(f'请先生成结果目录: {path}')
    return {name + '/结果/' + p.relative_to(path).as_posix(): p.read_bytes() for p in path.rglob('*') if p.is_file()}

def find(files, suffix):
    keys = [k for k in files if k.endswith(suffix)]
    assert len(keys) == 1, (suffix, keys)
    return files[keys[0]]

def causal_features(intensity, wavelength):
    """逐帧波长方向中值修补，时间特征只读当前和过去。"""
    a = np.asarray(intensity, dtype=float).copy()
    assert a.ndim == 2 and len(a)>0 and a.shape[1]==len(wavelength)
    assert np.isfinite(a).all() and (a>=0).all()
    assert np.all(np.diff(wavelength)>0) and wavelength[0]<=341 and wavelength[-1]>=1023
    center = a[:, 2:-2]
    neighbors = np.stack([a[:, :-4], a[:, 1:-3], a[:, 3:-1], a[:, 4:]])
    med = np.median(neighbors, axis=0)
    mad = np.median(np.abs(neighbors-med), axis=0)
    threshold = np.maximum(np.maximum(150., .45*med), 6*1.4826*mad)
    mask = (np.abs(center-med)>threshold) & (center<65535) & np.all(neighbors<65535,axis=0)
    center[mask] = med[mask]
    edges = np.linspace(341, 1023, 17)
    bands = []
    for lo, hi in zip(edges[:-1],edges[1:]):
        # 同一帧的分段线性光谱积分，不在时间方向插入未来帧。
        wave = np.r_[lo,wavelength[(wavelength>lo)&(wavelength<hi)],hi]
        vals = np.array([np.interp(wave,wavelength,row) for row in a])
        bands.append(np.trapezoid(vals,wave,axis=1)/(hi-lo))
    bands = np.array(bands).T
    total = bands.sum(axis=1,keepdims=True)
    base = np.c_[np.log1p(bands),bands/np.maximum(total,1),np.log1p(total),
                 (intensity>=65535).mean(axis=1)]
    ix = np.arange(len(base))
    past = base[np.maximum(ix-20,0)]
    sums = np.vstack([np.zeros((1,base.shape[1])),np.cumsum(base,axis=0)])
    start = np.maximum(ix-19,0)
    mean = (sums[ix+1]-sums[start])/(ix-start+1)[:,None]
    return np.c_[base,mean,base-past], int(mask.sum())

def load_data():
    q1,q2 = read_zip('第一问'),read_zip('第二问')
    repairs = pd.read_csv(io.BytesIO(find(q1,'异常点修补明细.csv')))
    events = pd.read_csv(io.BytesIO(find(q2,'候选时滞片段.csv')))
    events = events[events['复核后局部时滞（s）'].notna()].copy()
    heats, audit = [], []
    for name in sorted(k for k in q1 if '/连续光谱模型/' in k and k.endswith('.npz')):
        key=Path(name).stem; number=int(key[:2])
        with np.load(io.BytesIO(q1[name])) as z:
            time,wave,clean=z['time_s'],z['wavelength_nm'],z['intensity']
            raw=clean.copy()
            for _,r in repairs[repairs['附件']==number].iterrows():
                raw[np.argmin(abs(time-r['时间（s）'])),np.argmin(abs(wave-r['波长（nm）']))]=r['原读数']
        x, fixed = causal_features(raw,wave)
        # 前缀一致性直接检查实时计算没有读未来帧。
        prefix,_=causal_features(raw[:100],wave)
        assert np.allclose(prefix,x[:100])
        with np.load(io.BytesIO(find(q2,'连续模型/'+key+'.npz'))) as z:
            gases=[PPoly(z[g+'_coefficients'],z['gas_break_s'],extrapolate=False) for g in ['co2','co']]
            oxygen=PPoly(z['oxygen_coefficients'],z['oxygen_break_s'],extrapolate=False)
            informative=bool(np.all(z['has_gas_change']))
        targets=np.stack([np.column_stack([g(time+d) for g in gases]) for d in HORIZONS],axis=1)
        samples=pd.read_csv(io.BytesIO(find(q2,'连续曲线数据/'+key+'.csv'))).to_numpy()
        assert np.allclose(samples[:,0],time)
        assert np.allclose(targets[:,0],samples[:,3:5],atol=1e-6)
        assert np.allclose(oxygen(time),samples[:,1],atol=1e-6)
        heats.append(dict(key=key,number=number,t=time,x=x,y=targets,informative=informative,
                          flow=oxygen.derivative()(time)))
        audit.append(dict(附件=number,炉号=key[3:],帧数=len(time),特征数=x.shape[1],
                          同帧修补点=fixed,有效烟气变化=informative,前缀一致=True))
    pd.DataFrame(audit).to_csv(OUT/'数据核验.csv',index=False,encoding='utf-8-sig')
    events.to_csv(OUT/'第二问有效时滞.csv',index=False,encoding='utf-8-sig')
    manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ['第一问','第二问'] for p in sorted((ROOT/folder/'结果').rglob('*')) if p.is_file()}
    (OUT/'输入来源.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return heats,events

def training(heats):
    xx,yy,ww=[],[],[]
    for h in heats:
        valid=np.isfinite(h['y']).all(axis=(1,2))
        indices=np.flatnonzero(valid)[::2]
        xx.append(h['x'][indices]); yy.append(h['y'][indices].reshape(-1,10))
        ww.append(np.full(len(indices),1/len(indices)))
    return np.vstack(xx),np.vstack(yy),np.concatenate(ww)

def estimator():
    return ExtraTreesRegressor(n_estimators=160,min_samples_leaf=12,max_features=.8,
                               random_state=20261127,n_jobs=4)

def score(number,model,gas,horizon,y,p):
    return dict(attachment=number,model=model,gas=gas,horizon_s=horizon,n=len(y),
                MAE=mean_absolute_error(y,p),RMSE=np.sqrt(mean_squared_error(y,p)),
                R2=r2_score(y,p) if np.ptp(y)>0 else np.nan)

def delay_weights(events,train_ids,gas):
    e=events[(events['附件'].isin(train_ids)) & (events['气体']==('CO₂' if gas=='CO2' else 'CO'))]
    # 每炉总权重相同，避免多事件炉支配时滞解释。
    lags=e.groupby('附件')['复核后局部时滞（s）'].median().to_numpy()
    return lags

def interpolate_forecasts(pred,lags,gas_index):
    return np.mean([np.array([np.interp(d,HORIZONS,row[:,gas_index]) for row in pred]) for d in lags],axis=0)

