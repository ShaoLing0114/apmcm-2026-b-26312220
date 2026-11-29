"""Rebuild the ten-heat results with the packaged inputs, without old ZIP files."""
from pathlib import Path
import subprocess
import sys
import os
import shutil
ROOT=Path(__file__).resolve().parent
env=os.environ.copy()
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:env[key]='1'
scripts=['第二问/solve_q2.py','第三问_阶段残差版/solve_q3.py',
         '第三问_分布适配版/solve_q3.py','第三问_分布适配版/solve_transfer.py',
         '第三问_分布适配版/verify_q3.py','第三问_分布适配版/verify_transfer.py',
         '核验补全.py','第三问_分布适配版/build_report.py',
         '论文/code/make_tables.py','论文/code/fig_q2.py','论文/code/fig_q3.py']
for script in scripts:
    print(f'运行 {script}',flush=True)
    subprocess.run([sys.executable,'-X','utf8',str(ROOT/script)],cwd=ROOT,env=env,check=True)
shutil.copy2(ROOT/'第三问_分布适配版/第三问分布差异与模型适配报告.pdf',ROOT/'十炉补全评估报告.pdf')
shutil.copy2(ROOT/'第三问_分布适配版/第三问分布差异与模型适配报告.txt',ROOT/'十炉补全评估报告.txt')
print('数值结果和图表已重建。论文源码已提供，可在论文目录运行 XeLaTeX 两次。')
