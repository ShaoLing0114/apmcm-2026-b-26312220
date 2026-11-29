"""第三问组合方式入口。四臂嵌套选参，输出中文表头的结果与覆盖率审计。"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from combine_q3 import (ARMS, GASES, HORIZONS, POLICIES, ArmRunner, candidate_policy, choose_best,
                        group_of, normalized_rmse, predict_from_components, single_candidates,
                        source_bank, support_coverage, weighted_ensemble)
from data_q3 import load_data
from model_q3 import components, fit_models, signature, source_weights, stage_features

HERE = Path(__file__).resolve().parent
METRIC_HEADER = ("附件", "组合方式", "气体", "提前量（s）", "样本数",
                 "平均绝对误差（m³/s）", "均方根误差（m³/s）", "决定系数")
MACRO_HEADER = ("组合方式", "气体", "提前量（s）", "平均绝对误差（m³/s）", "均方根误差（m³/s）", "平均决定系数")
COVER_HEADER = ("附件", "目标组", "组合方式", "残差分支覆盖率")
SELECT_HEADER = ("留出附件", "组合方式", "气体", "结构", "正则参数", "递推时间（s）", "内层归一化均方根误差")


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for row in rows:
            writer.writerow([round(float(v), 6) if isinstance(v, (float, np.floating)) else v for v in row])


def main():
    parser = argparse.ArgumentParser(description="第三问四臂嵌套对照")
    parser.add_argument("--output", type=Path, default=HERE / "结果")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    heats, _ = load_data()
    for h in heats:
        h["stage_x"], _ = stage_features(h["x"][:, :34])
    usable = sorted([h for h in heats if h["informative"]], key=lambda h: int(h["number"]))
    runner = ArmRunner()
    metrics, covers, selections, records = [], [], [], []

    for test in usable:
        test_no = int(test["number"])
        target_group = group_of(test)
        train = [h for h in usable if int(h["number"]) != test_no]
        scores = {arm: {g: {c: [] for c in POLICIES} for g in range(2)} for arm in ARMS}

        for val in train:
            inner_train = [h for h in train if int(h["number"]) != int(val["number"])]
            _, pooled = runner.multi_bundle(inner_train, "pooled")
            phase, optical = components(pooled, val["stage_x"])
            equal, weighted, _ = single_candidates(inner_train, val, runner)
            for c in POLICIES:
                pool_pred = predict_from_components(phase, optical, candidate_policy(c))
                for g in range(2):
                    scores["合训"][g][c].append(normalized_rmse(val, pool_pred, g))
                    scores["单炉集成"][g][c].append(normalized_rmse(val, equal[c], g))
                    scores["相似炉集成"][g][c].append(normalized_rmse(val, weighted[c], g))

        group_val = [h for h in train if group_of(h) == target_group]
        group_src = [h for h in train if group_of(h) != target_group]
        _, group_bundle = runner.multi_bundle(group_src, "group")
        for val in group_val:
            phase, optical = components(group_bundle, val["stage_x"])
            for c in POLICIES:
                pred = predict_from_components(phase, optical, candidate_policy(c))
                for g in range(2):
                    scores["分组迁移"][g][c].append(normalized_rmse(val, pred, g))

        selected = {}
        for arm in ARMS:
            selected[arm] = {}
            for g, gas in enumerate(GASES):
                best, means = choose_best(scores[arm][g])
                selected[arm][g] = best
                for c, value in means.items():
                    selections.append([test_no, arm, gas, c[0], c[1], c[2], value])
                records.append(dict(outer_test=test_no, arm=arm, gas=gas, structure=best[0],
                                    alpha=best[1], tau_s=best[2],
                                    inner=sorted(int(h['number']) for h in train),
                                    group_inner=sorted(int(h['number']) for h in group_val),
                                    group_source=sorted(int(h['number']) for h in group_src)))

        def policy_of(arm):
            return dict(modes=[selected[arm][g][0] for g in range(2)],
                        alphas=[selected[arm][g][1] for g in range(2)],
                        taus=[selected[arm][g][2] for g in range(2)])

        _, pooled = runner.multi_bundle(train, "pooled")
        phase, optical = components(pooled, test["stage_x"])
        predictions = {"合训": predict_from_components(phase, optical, policy_of("合训"))}

        single_preds = []
        for source in train:
            bundle = runner.single_bundle(source)
            key = ("single", int(source["number"]))
            p_phase, p_optical = runner.component(key, bundle, test)
            single_preds.append(predict_from_components(p_phase, p_optical, policy_of("单炉集成")))
        equal_pred, _ = weighted_ensemble(single_preds, np.full(len(train), 1 / len(train)))
        predictions["单炉集成"] = equal_pred
        sim_preds = []
        for source in train:
            bundle = runner.single_bundle(source)
            key = ("single", int(source["number"]))
            p_phase, p_optical = runner.component(key, bundle, test)
            sim_preds.append(predict_from_components(p_phase, p_optical, policy_of("相似炉集成")))
        weights = source_weights(source_bank(train), signature(test["stage_x"][19]))
        _, sim_pred = weighted_ensemble(sim_preds, weights)
        predictions["相似炉集成"] = sim_pred

        _, outer_group = runner.multi_bundle([h for h in train if group_of(h) != target_group], "group")
        g_phase, g_optical = components(outer_group, test["stage_x"])
        predictions["分组迁移"] = predict_from_components(g_phase, g_optical, policy_of("分组迁移"))

        valid = np.isfinite(test["y"]).all(axis=(1, 2))
        for arm, pred in predictions.items():
            for k, horizon in enumerate(HORIZONS):
                for g, gas in enumerate(GASES):
                    p = pred[valid, k, g]
                    y = test["y"][valid, k, g]
                    metrics.append(dict(attachment=test_no, model=arm, gas=gas, horizon_s=horizon, n=len(y),
                                        MAE=float(np.mean(abs(y - p))),
                                        RMSE=float(np.sqrt(np.mean((y - p) ** 2))),
                                        R2=float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
                                        if np.ptp(y) > 0 else np.nan))

        single_cov = [support_coverage(runner.single_bundle(h), test) for h in train]
        for arm, bundle in [("合训", pooled), ("分组迁移", outer_group)]:
            covers.append([test_no, target_group, arm, support_coverage(bundle, test)])
        covers.append([test_no, target_group, "单炉集成", float(np.mean(single_cov))])
        covers.append([test_no, target_group, "相似炉集成", float(np.dot(weights, single_cov))])
        print(f"附件 {test_no} 完成", flush=True)

    write_csv(out / "组合方式_逐炉指标.csv", METRIC_HEADER,
              [[m["attachment"], m["model"], m["gas"], m["horizon_s"], m["n"], m["MAE"], m["RMSE"], m["R2"]]
               for m in metrics])
    write_csv(out / "组间迁移_覆盖率.csv", COVER_HEADER, covers)
    write_csv(out / "组合方式_内层选参明细.csv", SELECT_HEADER, selections)
    (out / "组合方式_逐折参数.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    macro = {}
    for m in metrics:
        key = (m["model"], m["gas"], m["horizon_s"])
        macro.setdefault(key, []).append(m)
    macro_rows = [[model, gas, horizon,
                   float(np.mean([m["MAE"] for m in group])),
                   float(np.mean([m["RMSE"] for m in group])),
                   float(np.nanmean([m["R2"] for m in group]))]
                  for (model, gas, horizon), group in macro.items()]
    write_csv(out / "组合方式_十炉宏平均.csv", MACRO_HEADER, macro_rows)
    table = {}
    for row in macro_rows:
        if row[2] == 20:
            table[(row[0], row[1])] = row[3]
    print("\n=== 提前 20 秒，十炉宏平均平均绝对误差 ===")
    for arm in ARMS:
        print(f"{arm:6s} CO2 {table[(arm, 'CO2')]:.3f}  CO {table[(arm, 'CO')]:.3f}")
    summary = dict(candidate_count=18, candidates="2 结构 × 3 正则 × 3 递推",
                   outer="附件 1 至 10 十折留一", runtime_s=round(time.time() - started, 1))
    (out / "组合方式_摘要.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
