"""第二问入口。输出十炉曲线、耗氧与排烟关系、时滞证据和逻辑图。"""

import argparse
import csv
from dataclasses import astuple
from pathlib import Path

import numpy as np

from delay_q2 import event_matches, summarize
from plot_q2 import draw_heat, draw_logic, draw_matches, draw_relationships, setup_fonts
from relationships_q2 import aligned_windows, volume_bands
from signals_q2 import read_heats, reconstruct


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "Data"
SAMPLE_HEADER = ("记录时间（s）", "累计耗氧量（m³）", "氧枪流量（m³/s）", "CO₂ 排烟流量（m³/s）",
                 "CO 排烟流量（m³/s）", "CO₂ 累计排放量（m³）", "CO 累计排放量（m³）")


def write_csv(path, header, rows):
    """UTF-8 BOM 便于 Excel 直接读中文。没有估计值的单元格保留为空。"""
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for row in rows:
            writer.writerow([round(float(value), 6) if isinstance(value, (float, np.floating)) else value
                             for value in row])


def save_model(path, curves):
    """保存分段三次曲线的节点和系数，离开原始表也能查询模型。"""
    np.savez_compressed(
        path,
        oxygen_break_s=curves.oxygen_total.x, oxygen_coefficients=curves.oxygen_total.c,
        gas_break_s=curves.gas_rates[0].x,
        co2_coefficients=curves.gas_rates[0].c, co_coefficients=curves.gas_rates[1].c,
        has_gas_change=np.asarray(curves.informative),
    )


def check_curves(curves):
    heat = curves.heat
    end = heat.time[-1]
    fine = curves.samples(np.linspace(0, end, 8 * len(heat.time)))
    # 连续模型在记录范围内保持物理方向，累计始末与流量求和一致。
    assert np.isfinite(fine).all()
    assert np.all(np.diff(fine[:, [1, 5, 6]], axis=0) >= -1e-8)
    assert np.min(fine[:, 2:5]) >= -1e-8
    integral = curves.oxygen_rate.integrate(0, end)
    oxygen_added = fine[-1, 1] - fine[0, 1]
    balance_error = float(abs(integral - oxygen_added))
    assert balance_error < 1e-8
    assert np.allclose(fine[-1, 5:], [gas.integrate(0, end) for gas in curves.gas_rates], atol=1e-8)
    table = curves.samples(heat.time)
    oxygen_mae = float(np.mean(np.abs(table[:, 1] - heat.oxygen)))
    return (
        heat.number, heat.name, len(heat.time), end, table[0, 1], table[-1, 1],
        oxygen_added, oxygen_mae, balance_error,
        float(np.median(table[:, 2])), table[-1, 5], table[-1, 6],
        "有变化" if curves.informative[0] else "全程常数",
        "有变化" if curves.informative[1] else "全程常数",
    )


def write_lag_tables(output, matches, groups):
    write_csv(output / "候选时滞片段.csv", (
        "附件", "气体", "吹氧变化时刻（s）", "变化前流量（m³/s）", "变化后流量（m³/s）",
        "代表流量（m³/s）", "流量档", "正负平移最佳位置（s）", "正时滞试配（s）",
        "相关系数", "胜出幅度", "复核后局部时滞（s）", "换窗口最小值（s）", "换窗口最大值（s）",
        "扩大搜索时的最佳位置（s）", "复核结果",
    ), [astuple(row) for row in matches])

    def group_row(row):
        if row.heats >= 2 and row.matched >= 3:
            status = "可汇总跨炉结果，检查各炉差异"
        elif row.matched:
            status = "有局部候选，跨炉证据不足"
        else:
            status = "没有通过核对的片段"
        return (
            row.species, row.name, row.label, row.tested, row.matched, row.heats,
            "、".join(map(str, row.heat_ids)), row.nominal_flow, row.median_lag,
            row.lowest_lag, row.highest_lag, row.replay_min, row.replay_max, row.model_lag, status,
        )

    write_csv(output / "分流量时滞.csv", (
        "气体", "流量档", "流量范围（m³/s）", "筛查片段数", "通过片段数", "通过炉次",
        "通过的附件编号", "配对流量中位数（m³/s）", "复核后局部时滞中位数（s）",
        "炉间中位数最小值（s）", "炉间中位数最大值（s）", "窗口检查最小值（s）",
        "窗口检查最大值（s）", "单调约束试算（s）", "证据状态",
    ), [group_row(row) for row in groups])


def write_anchor_sensitivity(output, heats, anchor_s, default_matches):
    """改变耗氧代表点间距，核对匹配结果对重建设置的依赖。"""
    rows = []
    positions = sorted({max(2.0, anchor_s - 1), anchor_s, min(20.0, anchor_s + 1)})
    for spacing in positions:
        matches = default_matches if spacing == anchor_s else [
            match for heat in heats for match in event_matches(reconstruct(heat, spacing))
        ]
        for group in summarize(matches):
            stable = [r for r in matches if r.species == group.species and r.group == group.name and r.lag is not None]
            signatures = "、".join(f"附件{r.heat}({r.time:g}s，时滞{r.lag:g}s)" for r in stable)
            rows.append((spacing, group.species, group.name, group.tested, group.matched, group.heats,
                         group.median_lag, group.model_lag, signatures))
    write_csv(output / "重建设置敏感性.csv", (
        "耗氧代表点间距（s）", "气体", "流量档", "筛查片段数", "通过片段数", "通过炉次",
        "局部时滞中位数（s）", "单调约束试算（s）", "通过复核的局部结果",
    ), rows)


def solve(data_dir: Path, output: Path, font: Path | None, anchor_s: float) -> None:
    setup_fonts(font)
    heats = read_heats(data_dir)
    plots = output / "每炉六条曲线"
    values = output / "连续曲线数据"
    models = output / "连续模型"
    for directory in (plots, values, models):
        directory.mkdir(parents=True, exist_ok=True)

    all_curves, all_matches, all_bands, all_aligned, checks, notes = [], [], [], [], [], []
    for heat in heats:
        curves = reconstruct(heat, anchor_s)
        all_curves.append(curves)
        checks.append(check_curves(curves))
        matches = event_matches(curves)
        all_matches.extend(matches)
        all_bands.extend(volume_bands(curves))
        all_aligned.extend(aligned_windows(curves, matches))
        key = f"{heat.number:02d}_{heat.name}"
        write_csv(values / f"{key}.csv", SAMPLE_HEADER, curves.samples(heat.time))
        save_model(models / f"{key}.npz", curves)
        draw_heat(curves, plots / f"{key}.png")
        for note in curves.notes:
            notes.append((heat.number, note.series, note.start + 1, note.end + 1,
                          heat.time[note.start], note.old_value, note.new_value, note.note))
        print(f"附件 {heat.number:2d}  六条曲线已重建  时滞配对 {sum(row.lag is not None for row in matches)} 个",
              flush=True)

    groups = summarize(all_matches)
    write_lag_tables(output, all_matches, groups)
    write_anchor_sensitivity(output, heats, anchor_s, all_matches)
    write_csv(output / "异常筛查.csv", (
        "附件", "信号", "起始采样序号", "末尾采样序号", "起始时刻（s）", "原读数", "修补值", "处理",
    ), notes)
    write_csv(output / "每炉重建校验.csv", (
        "附件", "炉号", "采样时刻数", "记录时长（s）", "耗氧起值（m³）", "耗氧末值（m³）",
        "记录期间累计增加（m³）", "耗氧拟合对原读数平均绝对差（m³）", "耗氧积分闭合误差（m³）",
        "氧枪流量中位数（m³/s）", "CO₂ 累计排放（m³）", "CO 累计排放（m³）", "CO₂ 状态", "CO 状态",
    ), checks)
    write_csv(output / "耗氧分段与排烟增量.csv", (
        "附件", "累计耗氧区间起点（m³）", "累计耗氧区间终点（m³）", "开始时刻（s）", "结束时刻（s）",
        "区间中点 CO₂ 流量（m³/s）", "区间中点 CO 流量（m³/s）",
        "每多吹 100 m³ 氧的 CO₂ 排量（m³）", "每多吹 100 m³ 氧的 CO 排量（m³）",
    ), [astuple(row) for row in all_bands])
    write_csv(output / "局部对齐前后.csv", (
        "附件", "气体", "吹氧变化时刻（s）", "从记录起点的累计耗氧（m³）", "代表流量（m³/s）",
        "复核的局部时滞（s）", "对齐前烟气流量（m³/s）", "对齐后烟气流量（m³/s）",
        "对齐前每 100 m³ 氧的排气量（m³）", "对齐后每 100 m³ 氧的排气量（m³）",
    ), [astuple(row) for row in all_aligned])
    draw_relationships(all_curves, all_bands, output / "耗氧与排放关系.png")
    draw_matches(all_curves, all_matches, groups, output / "烟气时滞对齐.png")
    draw_logic(output / "第二问逻辑图.png")
    print(f"输出目录 {output.resolve()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="重建 APMCM B 题第二问的十炉吹氧和排烟信号")
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="十份 xlsb 所在的目录")
    parser.add_argument("--output", type=Path, default=HERE / "结果", help="输出目录")
    parser.add_argument("--font", type=Path, help="手工指定中文字体文件")
    parser.add_argument("--anchor", type=float, default=5.0, help="耗氧累计代表点之间的秒数")
    args = parser.parse_args()
    if not 2.0 <= args.anchor <= 20.0:
        parser.error("--anchor 应为 2 至 20 秒")
    solve(args.data, args.output, args.font, args.anchor)


if __name__ == "__main__":
    main()
