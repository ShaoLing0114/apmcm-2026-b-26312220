"""第一问入口。读取十份附件并输出连续曲面、验证表和逻辑图。"""

import argparse
import csv
from pathlib import Path
import re

import numpy as np

from plot_q1 import configure_fonts, draw_cleaning_examples, draw_logic_chart, draw_surface
from spectral_model import (
    CleanSpectrum,
    HeatSpectrum,
    SpikeRule,
    clean_spikes,
    read_spectrum,
    validate_by_hiding_points,
)


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "Data"
ATTACHMENT_PATTERN = re.compile(r"Attachment (\d+)\. Heat No\. ([^.]+)\.xlsb")
HOLDOUT_COUNT = 5000
HOLDOUT_SEED = 2026
SUMMARY_HEADER = (
    "附件", "炉号", "采样时刻数", "波长数", "记录时长（s）", "起始波长（nm）", "末端波长（nm）",
    "修补点数", "疑似到顶点数", "留点验证样本数", "平均绝对误差（W/cm²）",
    "均方根误差（W/cm²）", "平均绝对误差占实测均值（%）",
)
REPAIR_HEADER = ("附件", "炉号", "采样序号", "时间（s）", "波长（nm）", "原读数", "修补值")


def find_attachments(data_dir: Path) -> list[tuple[int, str, Path]]:
    """按附件编号排序。检查 1 至 10 都存在且各有一份。"""
    attachments = []
    for path in data_dir.glob("*.xlsb"):
        match = ATTACHMENT_PATTERN.fullmatch(path.name)
        if match:
            attachments.append((int(match[1]), match[2], path))
    attachments.sort()
    if [number for number, _, _ in attachments] != list(range(1, 11)):
        raise ValueError(f"在 {data_dir} 中需要各有一份编号为 1 至 10 的原始附件")
    return attachments


def save_surface_data(
    path: Path, source: str, spectrum: HeatSpectrum, clean: CleanSpectrum,
) -> None:
    """保存整张实测网格及清洗标记，供任意时间和波长重算。"""
    np.savez_compressed(
        path,
        source=source,
        interpolation="bilinear",
        sequence=spectrum.sequence.astype(np.int64),
        time_s=spectrum.time_s,
        wavelength_nm=spectrum.wavelength_nm,
        intensity=clean.intensity,
        repaired=clean.repaired,
        possible_saturation=clean.possible_saturation,
    )


def analyze(data_dir: Path, output_dir: Path, grid: tuple[int, int], font: Path | None) -> None:
    attachments = find_attachments(data_dir)
    configure_fonts(font)
    surface_dir = output_dir / "三维光谱图"
    model_dir = output_dir / "连续光谱模型"
    surface_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    rule = SpikeRule()
    summary_rows = []
    repair_rows = []
    for number, heat_id, path in attachments:
        spectrum = read_spectrum(path)
        clean = clean_spikes(spectrum.intensity, rule)
        errors = validate_by_hiding_points(spectrum, clean, HOLDOUT_COUNT, HOLDOUT_SEED + number)
        fixed_rows, fixed_cols = np.where(clean.repaired)
        saturation_count = int(np.count_nonzero(clean.possible_saturation))
        identifier = f"{number:02d}_{heat_id}"

        save_surface_data(model_dir / f"{identifier}.npz", path.name, spectrum, clean)
        draw_surface(spectrum, clean, number, heat_id, surface_dir / f"{identifier}.png", grid)
        if number == 1:
            draw_cleaning_examples(spectrum, clean, output_dir / "清洗前后对照.png")

        summary_rows.append((
            number, heat_id, len(spectrum.time_s), len(spectrum.wavelength_nm), spectrum.time_s[-1],
            spectrum.wavelength_nm[0], spectrum.wavelength_nm[-1], len(fixed_rows), saturation_count,
            errors.count, round(errors.mae, 2), round(errors.rmse, 2), round(errors.normalized_mae_pct, 2),
        ))
        for row, col in zip(fixed_rows, fixed_cols):
            repair_rows.append((
                number, heat_id, int(spectrum.sequence[row]), spectrum.time_s[row], spectrum.wavelength_nm[col],
                spectrum.intensity[row, col], clean.intensity[row, col],
            ))
        print(
            f"附件 {number:02d}  炉号 {heat_id}  修补 {len(fixed_rows)} 点  "
            f"疑似到顶 {saturation_count} 点  留点 MAE {errors.mae:.2f}",
            flush=True,
        )

    draw_logic_chart(output_dir / "第一问逻辑图.png")
    for name, header, rows in (
        ("每炉验证汇总.csv", SUMMARY_HEADER, summary_rows),
        ("异常点修补明细.csv", REPAIR_HEADER, repair_rows),
    ):
        with (output_dir / name).open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows)
    print(f"输出目录 {output_dir.resolve()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="重建 APMCM B 题第一问的十炉连续光谱")
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="含有 10 份 xlsb 附件的目录")
    parser.add_argument("--output", type=Path, default=HERE / "结果", help="输出目录")
    parser.add_argument("--font", type=Path, help="手工指定中文字体文件")
    parser.add_argument("--grid", nargs=2, type=int, default=(200, 280), metavar=("时间点数", "波长点数"),
                        help="三维图的展示网格尺寸。全部实测坐标仍保存在模型中")
    args = parser.parse_args()
    if min(args.grid) < 2:
        parser.error("--grid 的两个尺寸都至少为 2")
    analyze(args.data, args.output, tuple(args.grid), args.font)


if __name__ == "__main__":
    main()
