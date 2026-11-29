"""Refresh result-dependent prose from the ten-heat outputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parents[1]; R=P.parent
Q=R/'第三问_分布适配版/结果'
m=pd.read_csv(Q/'十炉宏平均.csv'); h=pd.read_csv(Q/'逐炉指标.csv')
c=pd.read_csv(Q/'组合方式_十炉宏平均.csv')
b=pd.read_csv(R/'第二问/结果/耗氧分段与排烟增量.csv').groupby('累计耗氧区间起点（m³）').median(numeric_only=True)
def at(g,d=20,k='相似炉选参',field='MAE'):
    return float(m[(m.model==k)&(m.gas==g)&(m.horizon_s==d)].iloc[0][field])
def arm(a,g):
    return float(c[(c['组合方式']==a)&(c['气体']==g)&(c['提前量（s）']==20)].iloc[0]['平均绝对误差（m³/s）'])
def heat(n,g,field='MAE'):
    return float(h[(h.attachment==n)&(h.model=='相似炉选参')&(h.gas==g)&(h.horizon_s==20)].iloc[0][field])
gain={g:100*(1-at(g)/at(g,k='仅时间基线')) for g in ['CO2','CO']}
q3=(rf'Under ten-heat leave-one-heat-out validation, the 20 s MAEs are {at("CO2"):.2f} m$^3$/s for CO$_2$ and {at("CO"):.2f} m$^3$/s for CO '
    rf'($R^2$ {at("CO2",field="R2"):.3f} and {at("CO",field="R2"):.3f}), {gain["CO2"]:.1f}\% and {gain["CO"]:.1f}\% lower than the time-only baseline. '
    rf'At 40 s, MAEs are {at("CO2",40):.2f} and {at("CO",40):.2f} m$^3$/s. '
    'Pooled training outperforms per-heat ensembles, but similarity-weighted selection does not consistently improve on uniform selection. Heat 1 remains a difficult held-out case.')
q2=(r'Six process signals are reconstructed with shape-preserving PCHIP. Integrated lance flow agrees with the reconstructed oxygen increment within $10^{-8}$ m$^3$. '
    rf'CO$_2$ yield per 100 m$^3$ oxygen decreases from {b.loc[500].iloc[-2]:.1f} to {b.loc[2500].iloc[-2]:.1f} m$^3$, while CO yield rises from {b.loc[0].iloc[-1]:.1f} to {b.loc[1500].iloc[-1]:.1f} m$^3$. '
    r'Seven of 88 candidate event--gas pairs pass the checks. CO$_2$ delays are 17.0 s at 5.39 m$^3$/s and 37.5 s at 10.64 m$^3$/s; the medium-flow CO median is 17.0 s. The constrained nominal delay is 27.25 s. These sparse observations do not establish a unique physical flow--delay law.')
def transform(name,fn):
    p=P/name;p.write_text(fn(p.read_text(encoding='utf-8')),encoding='utf-8')
def paragraph(s,prefix,new):
    parts=s.split('\n\n'); found=False
    for i,p in enumerate(parts):
        if p.startswith(prefix):parts[i]=new;found=True
    assert found,prefix
    return '\n\n'.join(parts)
for name in ['abstract.tex','sec8.tex']:
    transform(name,lambda s:paragraph(paragraph(s,'For Question~2,','For Question~2, '+q2),'For Question~3,','For Question~3, a 51-dimensional causal feature vector, time-spline baseline and kernel ridge predictor are retained. '+q3))
transform('sec2.tex',lambda s:s.replace('Attachment~1 has identically zero CO$_2$ and CO columns. It is retained for spectral analysis and prediction but excluded from gas-model scoring.',
    'The supplemented Attachment~1 restores both measured gas channels; its sample indices, spectra and oxygen records are identical to the previous file. All ten heats are included in gas-model training and heat-wise evaluation.'))
transform('sec1.tex',lambda s:s.replace('Oxygen-balance closure error is 0.04\\%--0.12\\%.',r'The integral of reconstructed lance flow closes against the reconstructed oxygen increment within $10^{-8}$ m$^3$.'))
transform('sec1.tex',lambda s:'\n'.join(r'\item \textbf{Causal leave-one-heat-out prediction.} '+q3 if line.startswith(r'\item \textbf{Causal leave-one-heat-out prediction.}') else line for line in s.split('\n')))
def q2text(s):
    s=s.replace('Attachment~1 is separately treated as non-informative for gas scoring.','The supplemented Heat 1 also passes these checks and is included in gas scoring.')
    s=s.replace('Oxygen-balance closure error is 1.5--4.1 m$^3$ per heat, or 0.04\\%--0.12\\%.',r'The integral of $Q(t)$ closes against the reconstructed oxygen increment within $10^{-8}$ m$^3$. This numerical identity is distinct from the pointwise smoothing discrepancy relative to the recorded oxygen series.')
    s=s.replace('43 candidate events per gas, or 86 event--gas pairs','44 candidate events per gas, or 88 event--gas pairs').replace('Seven of 86','Seven of 88')
    s=paragraph(s,'During the first 500',rf'Across all ten heats, the first 500 m$^3$ oxygen band has median CO$_2$ and CO yields of {b.loc[0].iloc[-2]:.1f} and {b.loc[0].iloc[-1]:.1f} m$^3$ per 100 m$^3$ oxygen. '
       rf'In the 500--1,000 m$^3$ band they are {b.loc[500].iloc[-2]:.1f} and {b.loc[500].iloc[-1]:.1f}. '
       rf'CO$_2$ yield falls to {b.loc[2500].iloc[-2]:.1f} in the 2,500--3,000 m$^3$ band; CO reaches {b.loc[1500].iloc[-1]:.1f} in the 1,500--2,000 m$^3$ band. '
       r'Heat 1 contributes 9,350.40 m$^3$ CO$_2$ and 24,869.075 m$^3$ CO over its 739 s record. It adds two candidate event--gas pairs, neither of which passes the delay checks.')
    return s
transform('sec5.tex',q2text)
def q3text(s):
    w=pd.read_csv(Q/'相似训练炉权重.csv').groupby('test').weight.apply(lambda x:1/(x*x).sum())
    s=s.replace('Effective contributing heat count is 5.4--7.7.',f'Effective contributing heat count is {w.min():.1f}--{w.max():.1f}.')
    s=paragraph(s,'Outer validation is',r'Outer validation holds out each of the ten labelled heats in turn. The remaining nine heats enter an inner leave-one-heat-out loop with eight training heats per inner split. The held-out heat never enters fitting, scaling or label-based selection. Scoring uses $t\le T_{\mathrm{end}}-40$ s for every horizon; macro averages weight each heat equally. The final deployment model is fitted separately using all ten heats. The supplemented data were not used to search for a new architecture after observing Heat 1 test errors.')
    s=paragraph(s,'At a 20 s horizon,',q3)
    s=paragraph(s,'The time-only baseline achieves',rf'The time-only baseline has 20 s MAEs {at("CO2",k="仅时间基线"):.2f} and {at("CO",k="仅时间基线"):.2f} m$^3$/s. Uniform selection gives {at("CO2",k="统一参数对照"):.2f} and {at("CO",k="统一参数对照"):.2f}. The similarity-selected model gives {at("CO2"):.2f} and {at("CO"):.2f}. Its extra selection mechanism has no consistent advantage on the supplemented dataset; all alternatives remain reported under identical outer splits.')
    s=paragraph(s,'For CO$_2$, error decreases',rf'The stage-residual comparator was refitted on the same ten-heat splits, yielding MAEs {at("CO2",k="上一版阶段残差"):.2f} and {at("CO",k="上一版阶段残差"):.2f} m$^3$/s. Without output smoothing the main model yields {at("CO2",k="未递推回归"):.2f} and {at("CO",k="未递推回归"):.2f}. These small differences do not establish a robust superiority of one tuning strategy.')
    s=paragraph(s,'Attachment~8 achieves',rf'Heat 1 has 20 s MAEs {heat(1,"CO2"):.2f} and {heat(1,"CO"):.2f} m$^3$/s, with $R^2$ {heat(1,"CO2","R2"):.3f} and {heat(1,"CO","R2"):.3f}. Its negative CO$_2$ $R^2$ indicates poor generalisation. The time-only baseline performs better on this heat. Because its own labels remain excluded from its training fold, adding these labels enables honest scoring rather than guaranteeing better predictions for this particular held-out heat. The other folds can use Heat 1 as a training heat.')
    s=paragraph(s,'Figure~\\ref{fig:q3pred} shows',r'Figure~\ref{fig:q3pred} contrasts the difficult Heat 1 with Heat 8. The full common scoring window is displayed, including the early period. Large Heat 1 deviations remain visible rather than being removed from the evaluation.')
    s=s.replace('Attachments~2 and 8','Attachments~1 and 8')
    s=paragraph(s,'Pooled training with uniform',rf'At 20 s, pooled training yields MAEs {arm("合训","CO2"):.2f} and {arm("合训","CO"):.2f} m$^3$/s. The nine-model per-heat ensemble yields {arm("单炉集成","CO2"):.2f} and {arm("单炉集成","CO"):.2f}; similarity-weighted ensembling gives {arm("相似炉集成","CO2"):.2f} and {arm("相似炉集成","CO"):.2f}. Group transfer yields {arm("分组迁移","CO2"):.2f} and {arm("分组迁移","CO"):.2f}. Pooling remains preferable to the tested ensemble and transfer alternatives.')
    s=paragraph(s,'Flame-spectrum features contain',rf'On the ten-heat average, spectral prediction improves 20 s MAE relative to elapsed time alone by {gain["CO2"]:.1f}\% for CO$_2$ and {gain["CO"]:.1f}\% for CO. The gains are not universal: Heat 1 fails to benefit, and at 40 s the CO model is slightly worse than the time-only baseline. Thus the present model supports offline estimation but not a claim of uniformly reliable prediction across heats. Horizons represent future analyser readings; the nominal 27.25 s physical-delay summary is not substituted for the prediction horizon.')
    return s
transform('sec6.tex',q3text)
def evaltext(s):
    s=s.replace('Only nine heats','Only ten heats').replace('Seven of 86','Seven of 88')
    return paragraph(s,'For Question~3, prediction errors',r'For Question~3, all horizons and baselines are re-evaluated on ten heats. Similarity-weighted selection does not consistently improve uniform selection; Heat 1 has negative CO$_2$ $R^2$. The pre-existing candidate grid is retained, and no extra architecture is chosen using the outer test results. Further improvement requires independent heats or a separate development/validation split.')
transform('sec7.tex',evaltext)
transform('appendix.tex',lambda s:s.replace('Heat~1 is included for completeness; its gas signals are identically zero.','Heat~1 uses the supplemented measured gas signals and participates in all reported gas statistics.'))
print(q3)
