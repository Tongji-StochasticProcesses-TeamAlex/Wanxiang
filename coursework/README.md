# 随机过程期末作业 · 次日光伏功率预测

小组仓库 [Tongji-StochasticProcesses-TeamAlex/Wanxiang](https://github.com/Tongji-StochasticProcesses-TeamAlex/Wanxiang)。实验基于明月·万象路线 B 的提交 `065315cc5542dcdc6963332a47c5f21e691dbae8`。小组实验集中在 `coursework/` 下。

| 内容 | 入口 |
| --- | --- |
| 实验报告 | [PDF](实验报告.pdf) · [LaTeX 源稿](report/report.tex) |
| 第一题、第二题 | [`reproduce.sh`](reproduce.sh) · [`pvod/analyze.py`](pvod/analyze.py) |
| 第三题提交接口 | [`student/solution.py`](student/solution.py) · [原版 `run.py`](student/run.py) |
| 第三题基线、候选和扩展验证 | [`student/baseline.py`](student/baseline.py) · [`student/evaluate_structure.py`](student/evaluate_structure.py) · [`student/evaluate.py`](student/evaluate.py) |
| 源数据对应的汇总表和报告插图 | [`results/`](results/) |
| 7 分钟汇报安排和可用素材 | [汇报素材](report/汇报素材.md) |

## 环境与数据

已在 macOS arm64、Python 3.12.11 的 CPU 环境验证。`requirements.txt` 固定了这三道题用到的路线 B 锁定依赖子集。安装后可离线运行评测。第一题和第二题调用上游 `eneygyexpert` 源码，不需要 LLM 密钥。第三题提交接口只使用 NumPy、pandas 和 scikit-learn。

```bash
cd coursework
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

| 数据 | 位置 | 校验信息 |
| --- | --- | --- |
| 第一、二题的 `station00.csv` | Fork 已含 `packages/energy-expert/dataset/PVOD/station00.csv` | SHA-256 `d2bbc9f43c657d311df92b47b9d022679be9e47a8937dd7ab18d76e50cf47235` |
| 第三题课程包的 `train.csv` | 将教师发放的原文件放进 `coursework/student/` | SHA-256 `31688eb558c9122e65b9626cdd1c464d13d767d589b6823dc4428dcb6df8b30a` |
| 原版 `run.py` | `coursework/student/run.py` | 与发放文件逐字节一致，SHA-256 `707fcc7cef9b00340715a107bdee42982b26ab0ae95f6ff0ac5e788cb762108d` |

学生数据由课程包提供，供本地评测。公开仓库中的导出成果包括汇总指标、逐样本误差和报告插图。

## 一键复现与单题运行

```bash
# 在 coursework 中，放置 train.csv 并激活环境后
bash reproduce.sh
```

第一题直接调用上游 PVOD 入口。第二题复用上游数据加载和 `train_validation_test`，统一用一套测试区间和窗口预测。第一、二题均采用 96 步预测、96 步步长、96 步日周期。AutoRidge 的 MLForecast 1.0.2 原生 Optuna TPE 种子为 0，上游样例图种子为 42。

第二题在三方法比较以外增加了成对消融。两组逐步岭回归均加入前一日同刻功率，具有相同的训练区间、参数、预测点和起点观测。仅一组额外使用未来预报辐照。逐窗误差记录在 [`q2_nwp_ablation_windows.csv`](results/q2_nwp_ablation_windows.csv)。

```bash
# 第一题，当前目录为 coursework
cd ../packages/energy-expert
PYTHONPATH="$PWD" python examples/pvod_models_pipeline.py dataset/PVOD/station00.csv \
  --models SeasonalNaive AutoRidge --h 96 --step 96 --season-length 96 \
  --num-samples 3 --top-k 2 --plot --plot-windows 1 --plot-seed 42 \
  --output ../../coursework/results/q1
cd ../../coursework
python pvod/analyze.py q1
python pvod/analyze.py q2
```

```bash
# 第三题，当前目录为 coursework
cd student
python evaluate.py dev --initial  # 初版直接回归的失败诊断，可单独复算
python evaluate.py dev            # 原方案的三个开发折
python evaluate.py extended       # 3–11 月九个滚动折，共 81 个场站日
python evaluate_analog.py         # 上一轮 C 站相似日复核
python evaluate_structure.py      # 在第三组 27 个错开的预测日上验证模型结构
python evaluate_tuning.py         # 3–7 月微调，8–11 月复核，生成冻结参数决策
python evaluate_tuning.py --december-check  # 读取冻结决策，只回查 12 月
python evaluate.py official       # 课程规定的公开训练数据留出验证
python run.py                     # 老师原版驱动调用提交接口
```

第三题提交方案先用次日预报和前七天的辐照统计校准预报 GHI，再将校准 GHI 和预报温度输入逐站功率曲线，输出裁剪到装机范围内。三站共用一个直方图梯度提升辐照校准器，训练目标为实测与预报辐照之比，预报辐照作权重。种子为 `random_state=42`，关闭随机早停。逐站功率曲线以训练期实测辐照和温度拟合。

结构对照固定每月 5、15、23 日为预测日，同一场站任意两个八日样本互不重叠。3–7 月跨站选择结构，8–11 月 36 个场站日作确认。在确认组，三站平均 nMAE 由上一版的 **2.4364%** 降到 **2.1640%**，C 站由 **2.1937%** 降到 **2.0170%**。在辐照校准阶段引入历史优于在功率映射阶段再校正。12 月仅作定案后的回查，三站平均由 1.7982% 变为 1.8255%，C 站由 2.1714% 降为 2.0130%。参见[结构对照](results/q3_structure_sites.csv)、[辐照误差](results/q3_structure_irradiance.csv)和[逐日数据](results/q3_structure_cases.csv)。

固定结构后对辐照模型做了 [42 组参数的搜索](results/q3_tuning_grid.csv)。3–7 月选出的候选为 11 个叶节点、校准辐照权重 0.65。8–11 月复核包含 25 个新日期和 12 个历史对照日期。在 37 个日期的合并复核中，三站平均 nMAE 从 2.3703% 降到 2.3621%，C 站从 2.1118% 升到 2.1188%，因此提交参数仍为 **15 个叶节点、校准权重 0.75**。12 月回查在冻结决定之后执行。参见[跨月微调复核](results/q3_tuning_confirmation_summary.csv)和[12 月回查](results/q3_tuning_december.csv)。

预测接口接收同一场站的 672 行过去观测和 96 行次日预报，返回同顺序的 96 个 MW 值。按课程接口运行时请保留 `student/` 下的辅助源码 `baseline.py`、`analog_validation.py`、`station_analog.py` 和 `calibration.py`。nMAE 以百分比报告，包含夜间点。教师盲测使用之后的独立数据。

重编报告需要 XeLaTeX、CTeX 和 Fandol 字体。进入 `report/` 后执行两轮 `xelatex -interaction=nonstopmode -halt-on-error -jobname=实验报告 -output-directory=.. report.tex`。报告依赖 `results/` 中的矢量图。原始逐点输出由脚本写到被忽略的 `results/q1/`、`results/q2/` 和 `results/student_predictions.csv`。
