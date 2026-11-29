"""带状态的连续回归接口，输入连续到达的原始光谱。"""
from pathlib import Path
import argparse
import numpy as np
import joblib
from data_q3 import causal_features
from model_q3 import stage_features,predict_sequence

class StreamingPredictor:
    def __init__(self,wavelength_nm,model_path=None):
        self.bundle=joblib.load(model_path or Path(__file__).parent/'结果/相似炉选参模型.joblib')
        self.wavelength=np.asarray(wavelength_nm,dtype=float)
        self.reset()

    def reset(self):
        self.count=0;self.feature_state=None;self.output_state=None

    def update(self,intensity):
        raw=np.asarray(intensity,dtype=float)
        if raw.ndim==1:raw=raw[None,:]
        base,_=causal_features(raw,self.wavelength)
        features,self.feature_state=stage_features(base[:,:34],self.count,self.feature_state)
        result,_,_,self.output_state,self.active_policy=predict_sequence(self.bundle,features,self.count,self.output_state)
        self.count+=len(raw)
        return result

def predict(intensity,wavelength_nm,model_path=None):
    stream=StreamingPredictor(wavelength_nm,model_path)
    result=stream.update(intensity)
    return dict(horizon_s=stream.bundle['horizons'],gas=['CO2','CO'],flow_m3_s=result[-1])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path)
    args=p.parse_args()
    with np.load(args.input) as z:r=predict(z['intensity'],z['wavelength_nm'])
    print('提前秒数,CO2流量,CO流量')
    for d,v in zip(r['horizon_s'],r['flow_m3_s']):print(f'{d},{v[0]:.6f},{v[1]:.6f}')
