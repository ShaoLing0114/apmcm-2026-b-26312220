"""全程分布只用于诊断，起始光谱用于可实时获得的炉次描述。"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from data_q3 import load_data,OUT,HERE

def audit(heats):
    """输出逐炉分布、起始光谱描述和两两距离，不参与模型拟合。"""
    rows=[];levels=[];shapes=[]
    for h in heats:
        x=h['x'];initial=x[:20,:16].mean(axis=0);levels.append(float(x[:20,32].mean()));shapes.append(initial)
        brightness=x[:,32];saturation=x[:,33]
        rows.append(dict(附件=h['number'],炉号=h['key'][3:],记录时长_s=h['t'][-1],
             起始对数总光强=brightness[:20].mean(),全程对数总光强中位数=np.median(brightness),
             对数总光强四分位距=np.quantile(brightness,.75)-np.quantile(brightness,.25),
             平均饱和比例=saturation.mean(),起始饱和比例=saturation[:20].mean(),
             半秒光强变化中位数=np.median(abs(np.diff(brightness))),
             起始到全程中位数变化=np.median(brightness)-brightness[:20].mean(),
             CO2中位数=np.median(h['y'][:,0,0]),CO中位数=np.median(h['y'][:,0,1])))
    numbers=[h['number'] for h in heats]
    pd.DataFrame(rows).to_csv(OUT/'逐炉分布差异.csv',index=False,encoding='utf-8-sig')
    shapes=np.asarray(shapes)
    # 平移不变的光谱形状与亮度分别保留，避免亮度完全支配距离。
    features=np.c_[np.asarray(levels),shapes-shapes.mean(axis=1,keepdims=True)]
    distances=np.sqrt(np.mean((features[:,None,:]-features[None,:,:])**2,axis=2))
    pd.DataFrame(distances,index=numbers,columns=numbers).to_csv(OUT/'起始光谱距离.csv',encoding='utf-8-sig')
    pd.DataFrame(features,index=numbers).to_csv(OUT/'起始光谱描述.csv',encoding='utf-8-sig')
    return rows

def main():
    OUT.mkdir(exist_ok=True)
    (HERE/'开发检查').mkdir(exist_ok=True)
    heats,events=load_data();audit(heats)
    joblib.dump((heats,events),HERE/'开发检查'/'features_cache.joblib')
    print(pd.read_csv(OUT/'逐炉分布差异.csv').to_string(index=False))

if __name__=='__main__':main()
