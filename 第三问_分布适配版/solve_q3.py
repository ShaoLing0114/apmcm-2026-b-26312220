"""拟合与检验记录进程和光谱状态的联合连续回归。"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from data_q3 import load_data,OUT,HERE,score,delay_weights,interpolate_forecasts
from model_q3 import stage_features,fit_models,components,mixed,smooth,make_bank,choose,signature,predict_sequence

def main():
    OUT.mkdir(exist_ok=True)
    # 每次正式运行从用户压缩包重新核对输入。
    heats,events=load_data()
    for h in heats:h['stage_x'],_=stage_features(h['x'][:,:34])
    from audit_distribution import audit
    audit(heats)
    usable=[h for h in heats if h['informative']]
    cache={};isolation=[];policies=[];candidates=[];metrics=[];dynamics=[];lags=[];banks={};attention=[]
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
        bank=make_bank(inner(train,test['number']),test['number']);banks[str(test['number'])]=bank
        global_policy,_,_=choose(bank)
        policy,rows,source_weights=choose(bank,signature(test['stage_x'][19]));candidates+=rows
        attention.extend(dict(test=test['number'],source=source,weight=float(weight)) for source,weight in zip(bank['heats'],source_weights))
        policies.append(dict(outer_test=test['number'],train=[h['number'] for h in train],**policy))
        bundle=fit_models(train);bundle['selection_bank']=bank;bundle['global_policy']=global_policy
        phase,optical=components(bundle,test['stage_x'])
        policies[-1]['initial_bounds']=bundle['initial_bounds']
        pred,raw,taus,_,_=predict_sequence(bundle,test['stage_x'])
        uniform,_,_,_,_=predict_sequence(bundle,test['stage_x'],adaptive=False)
        # 两个固定基线均使用相同训练炉，不参与新模型输出。
        previous=pd.read_csv(HERE.parent/'第三问_阶段残差版'/'结果'/f"{test['key']}_留炉预测.csv")
        old=np.stack([np.column_stack([previous[f'{gas}_prediction_{d}s'] for gas in ['CO2','CO']]) for d in [0,10,20,30,40]],axis=1)
        assert np.allclose(previous.time_s,test['t'])
        models={'相似炉选参':pred,'统一参数对照':uniform,'未递推回归':raw,'仅时间基线':phase,'上一版阶段残差':old}
        data={'time_s':test['t'],'tau_CO2_s':taus[:,0],'tau_CO_s':taus[:,1],'initial_log_brightness':test['stage_x'][:,51],
              'phase_supported':(test['t']>=9.5)&(test['stage_x'][:,51]>=bundle['initial_bounds'][0])&(test['stage_x'][:,51]<=bundle['initial_bounds'][1])}
        valid=np.isfinite(test['y']).all(axis=(1,2))
        for k,d in enumerate([0,10,20,30,40]):
            for g,gas in enumerate(['CO2','CO']):
                data[f'{gas}_truth_{d}s']=test['y'][:,k,g]
                for name,p in models.items():
                    metrics.append(score(test['number'],name,gas,d,test['y'][valid,k,g],p[valid,k,g]))
                    dynamics.append(dict(attachment=test['number'],model=name,gas=gas,horizon_s=d,
                        mean_step=float(np.mean(abs(np.diff(p[valid,k,g])))),truth_mean_step=float(np.mean(abs(np.diff(test['y'][valid,k,g]))))))
                for tag,p in [('prediction',pred),('raw',raw),('uniform',uniform),('time_baseline',phase),('previous',old)]:
                    data[f'{gas}_{tag}_{d}s']=p[:,k,g]
        for g,gas in enumerate(['CO2','CO']):
            evidence=delay_weights(events,[h['number'] for h in train],gas)
            data[f'{gas}_delay_evidence_mean']=interpolate_forecasts(pred,evidence,g)
            lags.append(dict(test=test['number'],gas=gas,train=[h['number'] for h in train],lags_s=evidence.tolist()))
        pd.DataFrame(data).to_csv(OUT/f"{test['key']}_留炉预测.csv",index=False,encoding='utf-8-sig')
        print(f"附件 {test['number']} 完成 {policy}",flush=True)
    bank=make_bank(inner(usable,0),0);banks['0']=bank
    policy,rows,_=choose(bank);candidates+=rows
    policies.append(dict(outer_test=0,train=[h['number'] for h in usable],**policy))
    final=fit_models(usable);final['policy']=policy;final['global_policy']=policy;final['selection_bank']=bank;final['horizons']=[0,10,20,30,40]
    policies[-1]['initial_bounds']=final['initial_bounds']
    joblib.dump(final,OUT/'相似炉选参模型.joblib')
    df=pd.DataFrame(metrics);df.to_csv(OUT/'逐炉指标.csv',index=False,encoding='utf-8-sig')
    df[df.attachment.isin([h['number'] for h in usable])].groupby(['model','gas','horizon_s'])[['MAE','RMSE','R2']].mean().reset_index().to_csv(OUT/'十炉宏平均.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(dynamics).to_csv(OUT/'逐帧变化.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(attention).to_csv(OUT/'相似训练炉权重.csv',index=False,encoding='utf-8-sig')
    (OUT/'内层验证库.json').write_text(json.dumps(banks,ensure_ascii=False),encoding='utf-8')
    pd.DataFrame(candidates).to_csv(OUT/'内层参数评分.csv',index=False,encoding='utf-8-sig')
    for name,data in [('逐折参数.json',policies),('内外层隔离.json',isolation),('逐折时滞.json',lags)]:
        (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    summary=dict(total_frames=sum(len(h['t']) for h in heats),input_features=51,support_features=17,
                 final_policy=policy,horizons=[0,10,20,30,40],sample_interval_s=.5,
                 provenance='Existing heats reused for iterative model development; nested selection excludes each test heat from parameter fitting.')
    (OUT/'运行摘要.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
