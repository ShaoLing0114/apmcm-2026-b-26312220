"""检验因果状态、分布适配选参来源和导出结果。"""
from pathlib import Path
import io,json,zipfile
import numpy as np
import pandas as pd
from predict_q3 import StreamingPredictor,predict
from model_q3 import smooth_frames,stage_features,components,CONFIGS,TAUS,FALLBACK
from data_q3 import causal_features

HERE=Path(__file__).resolve().parent;OUT=HERE/'结果'
MODELS=['相似炉选参','统一参数对照','未递推回归','仅时间基线','上一版阶段残差']
HORIZONS=[0,10,20,30,40]

with np.load(HERE.parent/'第一问'/'结果'/'连续光谱模型'/'02_6B03206.npz') as a:
    raw=a['intensity'][:200];wave=a['wavelength_nm']
full=StreamingPredictor(wave).update(raw)
s=StreamingPredictor(wave)
chunked=np.concatenate([s.update(raw[:1]),s.update(raw[1:18]),s.update(raw[18:71]),s.update(raw[71:])])
assert np.allclose(full,chunked,atol=1e-8,rtol=1e-8)
assert np.allclose(predict(raw,wave)['flow_m3_s'],full[-1])
prefix=StreamingPredictor(wave).update(raw[:100]);assert np.allclose(prefix,full[:100])
altered=raw.copy();altered[100:]*=1.4
assert np.allclose(StreamingPredictor(wave).update(altered)[:100],full[:100])
early=raw.copy();early[10:]*=1.3
assert np.allclose(StreamingPredictor(wave).update(early)[:10],full[:10])
s.reset();assert np.allclose(s.update(raw),full)
assert full.shape==(200,5,2) and np.isfinite(full).all() and (full>=0).all()

base,_=causal_features(raw,wave);features,_=stage_features(base[:,:34])
probe=features[40:].copy();probe[:,51]=s.bundle['initial_bounds'][0]-1
_,outputs=components(s.bundle,probe)
for i,(mode,_) in enumerate(CONFIGS):
    if mode=='residual':assert np.allclose(outputs[i],outputs[FALLBACK])

folds=json.loads((OUT/'内外层隔离.json').read_text(encoding='utf-8'))
assert len(folds)==100
for f in folds:
    assert f['outer_test'] not in f['train'] and f['inner_validation'] not in f['train']
    assert f['outer_test']!=f['inner_validation']

policies=json.loads((OUT/'逐折参数.json').read_text(encoding='utf-8'))
assert sorted(p['outer_test'] for p in policies)==list(range(11))
scores=pd.read_csv(OUT/'内层参数评分.csv')
candidates=len(CONFIGS)*len(TAUS)
assert len(scores)==11*2*candidates and (scores.groupby(['outer_test','gas']).size()==candidates).all()
for p in policies:
    assert p['outer_test'] not in p['train']
    for g,gas in enumerate(['CO2','CO']):
        a=scores[(scores.outer_test==p['outer_test'])&(scores.gas==gas)]
        best=a.sort_values(['inner_NRMSE','tau_s','alpha','mode'],ascending=[True,True,False,True]).iloc[0]
        assert p['alphas'][g]==best.alpha and p['taus'][g]==best.tau_s and p['modes'][g]==best['mode']

weights=pd.read_csv(OUT/'相似训练炉权重.csv')
assert np.allclose(weights.groupby('test').weight.sum(),1.)
assert weights.groupby('test').size().to_dict()=={n:9 for n in range(1,11)}
assert (weights.weight>=0).all()

metrics=pd.read_csv(OUT/'逐炉指标.csv')
assert len(metrics)==10*5*2*5 and set(metrics.model)==set(MODELS)
assert metrics.R2.notna().all()

macro=pd.read_csv(OUT/'十炉宏平均.csv')
assert len(macro)==50 and 'attachment' not in macro
recomputed=metrics.groupby(['model','gas','horizon_s'])[['MAE','RMSE','R2']].mean().reset_index()
assert np.allclose(macro[['MAE','RMSE','R2']],recomputed[['MAE','RMSE','R2']])

for path in sorted(OUT.glob('*_留炉预测.csv')):
    data=pd.read_csv(path);n=int(path.name[:2])
    policy=next(p for p in policies if p['outer_test']==n)
    supported=(data.time_s>=9.5)&(data.initial_log_brightness>=policy['initial_bounds'][0])&(data.initial_log_brightness<=policy['initial_bounds'][1])
    assert np.array_equal(supported,data.phase_supported)
    raw_pred=np.stack([np.column_stack([data[f'{g}_raw_{d}s'] for g in ['CO2','CO']]) for d in HORIZONS],axis=1)
    calculated,_=smooth_frames(raw_pred,data[['tau_CO2_s','tau_CO_s']].to_numpy())
    truth=np.stack([np.column_stack([data[f'{g}_truth_{d}s'] for g in ['CO2','CO']]) for d in HORIZONS],axis=1)
    valid=np.isfinite(truth).all(axis=(1,2))
    for k,d in enumerate(HORIZONS):
        for g,gas in enumerate(['CO2','CO']):
            assert np.allclose(data[f'{gas}_prediction_{d}s'],calculated[:,k,g])
            mae=float(np.mean(abs(data.loc[valid,f'{gas}_prediction_{d}s']-data.loc[valid,f'{gas}_truth_{d}s'])))
            r=metrics[(metrics.attachment==n)&(metrics.gas==gas)&(metrics.horizon_s==d)&(metrics.model=='相似炉选参')].iloc[0]
            assert np.isclose(mae,r.MAE)
    old=pd.read_csv(HERE.parent/'第三问_阶段残差版'/'结果'/path.name)
    assert np.allclose(old.time_s,data.time_s)
    for gas in ['CO2','CO']:
        for d in HORIZONS:
            assert np.allclose(old[f'{gas}_prediction_{d}s'],data[f'{gas}_previous_{d}s'])
            assert np.allclose(old[f'{gas}_truth_{d}s'],data[f'{gas}_truth_{d}s'],equal_nan=True)

dist=pd.read_csv(OUT/'起始光谱距离.csv',index_col=0)
assert [int(n) for n in dist.index]==[int(n) for n in dist.columns]
assert np.allclose(dist.values,dist.values.T,atol=1e-9)
assert np.allclose(np.diag(dist.values),0) and len(dist)==10
spread=pd.read_csv(OUT/'逐炉分布差异.csv');assert len(spread)==10

summary=json.loads((OUT/'运行摘要.json').read_text(encoding='utf-8'))
assert summary['total_frames']==13589 and summary['input_features']==51
assert json.loads((OUT/'内层验证库.json').read_text(encoding='utf-8')).keys()==set(str(n) for n in range(11))

record=('通过：整段与分批状态一致；前缀及未来扰动检查；换炉重置；输出非负；起始亮度越界回退；'
        f'内外层炉次隔离；内层 {len(scores)} 条评分与 11 组选参一致；相似炉权重归一；500 条指标齐全；'
        '导出预测与递推、误差一致；上一版预测和标签逐点一致；分布诊断表与距离矩阵完整。')
(HERE/'文档检查').mkdir(exist_ok=True)
(HERE/'文档检查'/'模型验收.txt').write_text(record,encoding='utf-8');print(record)
