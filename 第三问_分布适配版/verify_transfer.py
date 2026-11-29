"""四臂组合方式的校验：炉次隔离、选参来源、覆盖率与指标复算。"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "结果"
ARMS = ["合训", "单炉集成", "相似炉集成", "分组迁移"]
GASES = ["CO2", "CO"]
HORIZONS = [0, 10, 20, 30, 40]
CANDIDATES = 18


def group_of(number):
    return "6B" if int(number) <= 4 else "6C"


metrics = pd.read_csv(OUT / "组合方式_逐炉指标.csv")
assert len(metrics) == 10 * 4 * 2 * 5
assert set(metrics["组合方式"]) == set(ARMS)
assert sorted(set(metrics["附件"])) == list(range(1, 11))
assert (metrics["样本数"] > 0).all()
for column in ("平均绝对误差（m³/s）", "均方根误差（m³/s）"):
    assert np.isfinite(metrics[column]).all()
assert metrics[metrics["提前量（s）"] == 20]["决定系数"].notna().all()

macro = pd.read_csv(OUT / "组合方式_十炉宏平均.csv")
recomputed = (metrics.groupby(["组合方式", "气体", "提前量（s）"])
              [["平均绝对误差（m³/s）", "均方根误差（m³/s）"]].mean().reset_index())
merged = macro.merge(recomputed, on=["组合方式", "气体", "提前量（s）"], suffixes=("_存", "_算"))
assert len(merged) == len(macro) == 4 * 2 * 5
for column in ("平均绝对误差（m³/s）", "均方根误差（m³/s）"):
    assert np.allclose(merged[f"{column}_存"], merged[f"{column}_算"], atol=1e-9)

details = pd.read_csv(OUT / "组合方式_内层选参明细.csv")
assert len(details) == 10 * 4 * 2 * CANDIDATES
assert (details.groupby(["留出附件", "组合方式", "气体"]).size() == CANDIDATES).all()

records = json.loads((OUT / "组合方式_逐折参数.json").read_text(encoding="utf-8"))
assert len(records) == 10 * 4 * 2
for record in records:
    assert record["outer_test"] not in record["inner"]
    assert record["outer_test"] not in record["group_inner"]
    assert record["outer_test"] not in record["group_source"]
    target = group_of(record["outer_test"])
    if record["arm"] == "分组迁移":
        assert all(group_of(n) == target for n in record["group_inner"])
        assert all(group_of(n) != target for n in record["group_source"])
    subset = details[(details["留出附件"] == record["outer_test"]) & (details["组合方式"] == record["arm"])
                     & (details["气体"] == record["gas"])]
    best = subset.sort_values(["内层归一化均方根误差", "递推时间（s）", "结构", "正则参数"],
                              ascending=[True, True, True, False]).iloc[0]
    assert record["structure"] == best["结构"]
    assert np.isclose(record["alpha"], best["正则参数"])
    assert np.isclose(record["tau_s"], best["递推时间（s）"])

coverage = pd.read_csv(OUT / "组间迁移_覆盖率.csv")
assert len(coverage) == 10 * 4
assert set(coverage["组合方式"]) == set(ARMS)
assert coverage['残差分支覆盖率'].between(0,1).all()

record_text = '通过：400条逐炉指标、40条宏平均、1440条内层评分和80条选参记录；十炉隔离、分组来源及覆盖率范围检查。'
(HERE / "文档检查").mkdir(exist_ok=True)
(HERE / "文档检查" / "组合方式校验.txt").write_text(record_text, encoding="utf-8")
print(record_text)
