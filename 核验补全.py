"""Verify supplemented raw labels, causal features for all heats and source manifest."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
from python_calamine import CalamineWorkbook
from scipy.interpolate import PPoly
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'第三问_分布适配版'))
from data_q3 import causal_features
q=R/'第三问_分布适配版/结果'
manifest=json.loads((q/'输入来源.json').read_text(encoding='utf-8'))
assert all(hashlib.sha256((R/p).read_bytes()).hexdigest()==v for p,v in manifest.items())
for n in range(1,11):
    raw_path=next((R/'Data').glob(f'Attachment {n}. *.xlsb'))
    rows=CalamineWorkbook.from_path(str(raw_path)).get_sheet_by_index(0).to_python(skip_empty_area=False)
    a=np.asarray(rows[1:],dtype=float); wave=np.asarray(rows[0][1:-3],dtype=float)
    assert np.isfinite(a).all() and (a[:,1:]>=0).all() and np.all(np.diff(a[:,0])==1)
    key=next((R/'第一问/结果/连续光谱模型').glob(f'{n:02d}_*.npz')).stem
    t=(a[:,0]-a[0,0])*.5
    x,_=causal_features(a[:200,1:-3],wave)
    pre,_=causal_features(a[:100,1:-3],wave)
    changed=a[:200,1:-3].copy();changed[100:]*=1.4
    y,_=causal_features(changed,wave)
    assert np.allclose(pre,x[:100]) and np.allclose(y[:100],x[:100])
    z=np.load(R/'第二问/结果/连续模型'/f'{key}.npz')
    assert z['has_gas_change'].all()
    p=pd.read_csv(q/f'{key}_留炉预测.csv')
    for j,g in enumerate(['co2','co']):
        poly=PPoly(z[g+'_coefficients'],z['gas_break_s'],extrapolate=False)
        # The current signal screening reports no gas repairs for these data.
        assert np.allclose(poly(t),a[:,-2+j],atol=1e-8)
        for d in [0,10,20,30,40]:
            assert np.allclose(poly(t+d),p[f'{g.upper()}_truth_{d}s'],equal_nan=True,atol=1e-8)
audit=pd.read_csv(q/'数据核验.csv');assert audit['有效烟气变化'].all() and len(audit)==10
folds=json.loads((q/'逐折参数.json').read_text(encoding='utf-8'))
for f in folds:
    expected=set(range(1,11))-{f['outer_test']}
    assert set(f['train'])==expected
record='通过：十炉原始标签与连续模型、全部预测提前量标签一致；十炉前缀和未来扰动检查；全部标签有效；十折训练集合精确匹配；输入文件SHA256一致。'
(R/'数据核验记录.txt').write_text(record,encoding='utf-8')
print(record)
