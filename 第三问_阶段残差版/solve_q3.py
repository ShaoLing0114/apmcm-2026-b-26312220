"""拟合与检验记录进程和光谱状态的联合连续回归。"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from data_q3 import load_data,OUT,HERE,score,delay_weights,interpolate_forecasts
from model_q3 import stage_features,fit_models,components,mixed,smooth,select

def main():
    OUT.mkdir(exist_ok=True)
    # 每次正式运行从用户压缩包重新核对输入。
    heats,events=load_data()
    for h in heats:h['stage_x'],_=stage_features(h['x'][:,:34])
    usable=[h for h in heats if h['informative']]
    cache={};isolation=[];policies=[];candidates=[];metrics=[];dynamics=[];lags=[]
    def inner(train,outer):
        records=[]
        for val in train:
            subset=[h for h in train if h['number']!=val['number']];key=tuple(h['number'] for h in subset)
            if (key,val['number']) not in cache:
                b=fit_models(subset)
                for other in usable:
                    if other['number'] not in key:cache[(key,other['number'])]=components(b,other['stage_x'])
            phase,optical=cache[(key,val['number'])]
            records.append((val,phase,optical))
            isolation.append(dict(outer_test=outer,inner_validation=val['number'],train=list(key)))
        return records
    for test in heats:
        train=[h for h in usable if h['number']!=test['number']]
        policy,rows=select(inner(train,test['number']),test['number']);candidates+=rows
        policies.append(dict(outer_test=test['number'],train=[h['number'] for h in train],**policy))
        bundle=fit_models(train);phase,optical=components(bundle,test['stage_x'])
        policies[-1]['initial_bounds']=bundle['initial_bounds']
        raw=mixed(phase,optical,policy);pred,_=smooth(raw,policy['taus'])
        models={'阶段残差回归':pred,'未递推回归':raw,'仅时间基线':phase}
        data={'time_s':test['t'],'initial_log_brightness':test['stage_x'][:,51],
              'phase_supported':(test['t']>=9.5)&(test['stage_x'][:,51]>=bundle['initial_bounds'][0])&(test['stage_x'][:,51]<=bundle['initial_bounds'][1])}
        valid=np.isfinite(test['y']).all(axis=(1,2))
        for k,d in enumerate([0,10,20,30,40]):
            for g,gas in enumerate(['CO2','CO']):
                data[f'{gas}_truth_{d}s']=test['y'][:,k,g]
                for name,p in models.items():
                    metrics.append(score(test['number'],name,gas,d,test['y'][valid,k,g],p[valid,k,g]))
                    dynamics.append(dict(attachment=test['number'],model=name,gas=gas,horizon_s=d,
                        mean_step=float(np.mean(abs(np.diff(p[valid,k,g])))),truth_mean_step=float(np.mean(abs(np.diff(test['y'][valid,k,g]))))))
                for tag,p in [('prediction',pred),('raw',raw),('time_baseline',phase)]:
                    data[f'{gas}_{tag}_{d}s']=p[:,k,g]
        for g,gas in enumerate(['CO2','CO']):
            evidence=delay_weights(events,[h['number'] for h in train],gas)
            data[f'{gas}_delay_evidence_mean']=interpolate_forecasts(pred,evidence,g)
            lags.append(dict(test=test['number'],gas=gas,train=[h['number'] for h in train],lags_s=evidence.tolist()))
        pd.DataFrame(data).to_csv(OUT/f"{test['key']}_留炉预测.csv",index=False,encoding='utf-8-sig')
        print(f"附件 {test['number']} 完成 {policy}",flush=True)
    policy,rows=select(inner(usable,0),0);candidates+=rows
    policies.append(dict(outer_test=0,train=[h['number'] for h in usable],**policy))
    final=fit_models(usable);final['policy']=policy;final['horizons']=[0,10,20,30,40]
    policies[-1]['initial_bounds']=final['initial_bounds']
    joblib.dump(final,OUT/'阶段残差模型.joblib')
    df=pd.DataFrame(metrics);df.to_csv(OUT/'逐炉指标.csv',index=False,encoding='utf-8-sig')
    df[df.attachment.isin([h['number'] for h in usable])].groupby(['model','gas','horizon_s'])[['MAE','RMSE','R2']].mean().reset_index().to_csv(OUT/'十炉宏平均.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(dynamics).to_csv(OUT/'逐帧变化.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(candidates).to_csv(OUT/'内层参数评分.csv',index=False,encoding='utf-8-sig')
    for name,data in [('逐折参数.json',policies),('内外层隔离.json',isolation),('逐折时滞.json',lags)]:
        (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    summary=dict(total_frames=sum(len(h['t']) for h in heats),input_features=51,support_features=1,
                 final_policy=policy,horizons=[0,10,20,30,40],sample_interval_s=.5,
                 provenance='Existing heats reused for iterative model development; nested selection excludes each test heat from parameter fitting.')
    (OUT/'运行摘要.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
