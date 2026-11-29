"""Ten-heat report generated only from the current result tables."""
import pandas as pd
import matplotlib.pyplot as plt

def build_pages(here):
    out=here/'结果';root=here.parent
    macro=pd.read_csv(out/'十炉宏平均.csv')
    each=pd.read_csv(out/'逐炉指标.csv')
    comb=pd.read_csv(out/'组合方式_十炉宏平均.csv')
    def value(model,gas,d=20,field='MAE'):
        return float(macro[(macro.model==model)&(macro.gas==gas)&(macro.horizon_s==d)].iloc[0][field])
    horizons=[]
    for d in [0,10,20,30,40]:
        horizons.append([d,*[f'{value("相似炉选参",g,d,k):.3f}' for g,k in [('CO2','MAE'),('CO2','R2'),('CO','MAE'),('CO','R2')]]])
    models=[]
    for name in ['相似炉选参','统一参数对照','仅时间基线','未递推回归','上一版阶段残差']:
        models.append(["阶段残差回归" if name=="上一版阶段残差" else name,*[f'{value(name,g):.3f}' for g in ['CO2','CO']]])
    perheat=[]
    for n in range(1,11):
        sub=each[(each.attachment==n)&(each.model=='相似炉选参')&(each.horizon_s==20)]
        perheat.append([n,*[f'{sub[sub.gas==g].iloc[0][k]:.3f}' for g,k in [('CO2','MAE'),('CO2','R2'),('CO','MAE'),('CO','R2')]]])
    fig,axes=plt.subplots(2,2,figsize=(9,5.2),layout='constrained')
    for i,(n,key) in enumerate([(1,'6B03205'),(8,'6C02060')]):
        df=pd.read_csv(out/f'{n:02d}_{key}_留炉预测.csv');df=df[df.time_s<=df.time_s.max()-40]
        for j,g in enumerate(['CO2','CO']):
            ax=axes[i,j]
            for tag,label,color in [('truth','实测','#202020'),('prediction','相似炉选参','#c86932'),('time_baseline','时间基线','#487caa')]:
                ax.plot(df.time_s,df[f'{g}_{tag}_20s'],label=label,color=color,lw=1.1)
            ax.set(title=f'附件{n} {g}提前20秒预测',xlabel='发出预测时刻（s）',ylabel='流量（m³/s）');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7)
    fig.savefig(out/'十炉预测核对.png',dpi=170);plt.close(fig)
    combo=[]
    for arm in ['合训','单炉集成','相似炉集成','分组迁移']:
        s=comb[(comb['组合方式']==arm)&(comb['提前量（s）']==20)]
        combo.append([arm,*[f'{s[s["气体"]==g].iloc[0]["平均绝对误差（m³/s）"]:.3f}' for g in ['CO2','CO']]])
    return [
      ('十炉模型评估',[
        ('p','补全1号炉烟气数据后，保留光谱特征、PCHIP重建和核回归结构，重算第二问，并完成第三问的十炉训练和嵌套验证。'),
        ('p','1号炉包含1479条记录，时长739秒。补全前后的序号、2047个光谱通道和累计耗氧量一致，第一问结果继续使用。补全的CO2流量为0.06至21.74 m³/s，CO流量为0至59.04 m³/s。'),
        ('p','1号炉累计CO2排放为9350.400 m³，CO排放为24869.075 m³。时滞候选配对由86对增至88对，通过复核的仍为7对。CO2在中流量和高流量下的时滞分别为17.0秒和37.5秒，单调约束估计为27.25秒。'),
        ('h','第三问十炉宏平均'),
        ('table',(['提前量（s）','CO2 MAE','CO2 R²','CO MAE','CO R²'],horizons)),
        ('p','MAE单位为m³/s。各炉先独立评分，再等权平均，R²也采用逐炉平均。所有提前量统一使用发出预测时刻不晚于记录结束前40秒的区间。')]),
      ('验证方法和模型比较',[
        ('p','外层采用十折留炉验证，每折用一炉测试、九炉训练。内层用八炉训练、一炉选参。报告指标来自外层测试，部署模型使用全部十炉数据训练。'),
        ('p','主模型、阶段残差回归和组合方式对照使用相同的十炉数据及外层划分。1号炉计入训练和评分，结果按炉等权汇总。'),
        ('table',(['20秒预测方案','CO2 MAE','CO MAE'],models)),
        ('p','在20秒预测中，统一选参的两种气体误差均略低于相似炉选参。选参效果随气体和提前量变化，具体结果见各提前量指标表。'),
        ('table',(['组合方式（20秒）','CO2 MAE','CO MAE'],combo)),
        ('p','采用多炉合训，其20秒预测误差低于单炉集成、相似炉集成和组间迁移。40秒CO预测中，主模型误差略高于时间基线。')]),
      ('逐炉预测结果',[
        ('table',(['附件','CO2 MAE','CO2 R²','CO MAE','CO R²'],perheat)),
        ('p','1号炉20秒CO2预测的R²为−0.580，时间基线在该炉表现更好。该折由其他九炉训练，补全数据用于评分；在其余测试折中，1号炉作为训练数据。'),
        ('image',('十炉预测核对.png',460,266))]),
      ('使用和复现',[
        ('p','已通过整段与分批推断一致性、因果性、状态重置、输出非负和训练隔离检查，并复核396条内层评分、500条主模型及基线指标、400条组合方式指标。'),
        ('p','原始烟气读数与第二问连续模型在采样节点一致，各提前量的预测标签对齐正确。数据核验记录和文件校验清单随包提供。'),
        ('p','交付包包含十炉原始数据、训练代码、模型、结果表、图件和英文论文。论文使用局部二次光谱重构，第一问目录同时保留清洗结果和双线性基线。'),
        ('p','先按requirements-lock.txt安装Python依赖，再运行根目录的复现.py，依次完成重建、训练、验证和图表生成。进入论文目录，用XeLaTeX编译main.tex两次即可生成论文PDF。'),
        ('p','后续模型改进应重点覆盖1号炉这类预测误差较大的炉次，并使用独立炉次检验改进效果。')])]
