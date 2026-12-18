# 随机过程期末作业 · 次日光伏功率预测

小组仓库 [Tongji-StochasticProcesses-TeamAlex/Wanxiang](https://github.com/Tongji-StochasticProcesses-TeamAlex/Wanxiang)。实验基于明月·万象路线 B 的提交 `065315cc5542dcdc6963332a47c5f21e691dbae8`。小组实验集中在 `coursework/` 下。

| 内容 | 入口 |
| --- | --- |
| 实验报告 | [PDF](实验报告.pdf) · [LaTeX 源稿](report/report.tex) |
| 第一题、第二题 | [`reproduce.sh`](reproduce.sh) · [`pvod/analyze.py`](pvod/analyze.py) |
| 第三题提交接口 | [`student/solution.py`](student/solution.py) · [原版 `run.py`](student/run.py) |
| 第三题基线、候选和扩展验证 | [`student/baseline.py`](student/baseline.py) · [`student/evaluate.py`](student/evaluate.py) · [`student/evaluate_analog.py`](student/evaluate_analog.py) |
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
python evaluate_analog.py         # 错开预测日期，C 站 68 个后段对照日
python evaluate.py official       # 课程规定的公开训练数据留出验证
python run.py                     # 老师原版驱动调用提交接口
```

第三题使用同一条训练内规则给各场站选分支。共同分支是原版辐照岭回归，另一分支可为近七天历史转换比树，或按五种预报辐照特征匹配 24 个训练期相似日的转换比模型。两个分支按 1:1 平均。直方图梯度提升树使用 `random_state=42`，关闭随机早停。

每个场站在 3–7 月的 5 个训练内滚动折均使用月初以前的数据拟合候选。相似日组合需要平均改善至少 0.10 个百分点，并在至少 3 个月胜出，才替换原分支。此次仅 C 站满足条件。冻结规则后，8–11 月对 C 站检查了 68 个预测日，nMAE 从 **2.4473%** 降到 **2.3738%**，11 月退步。12 月课程留出仅在规则固定后回查，三站平均从上一版的 **1.6497%** 升到 **1.7982%**。分月及逐日数据见 [`q3_analog_summary.csv`](results/q3_analog_summary.csv) 和 [`q3_analog_cases.csv`](results/q3_analog_cases.csv)。

预测接口接收同一场站的 672 行过去观测和 96 行次日预报，返回同顺序的 96 个 MW 值。按课程接口运行时请保留 `student/` 下的辅助源码 `baseline.py`、`analog_validation.py`、`station_analog.py` 和 `calibration.py`。nMAE 以百分比报告，包含夜间点。教师盲测使用之后的独立数据。

重编报告需要 XeLaTeX、CTeX 和 Fandol 字体。进入 `report/` 后执行两轮 `xelatex -interaction=nonstopmode -halt-on-error -jobname=实验报告 -output-directory=.. report.tex`。报告依赖 `results/` 中的矢量图。原始逐点输出由脚本写到被忽略的 `results/q1/`、`results/q2/` 和 `results/student_predictions.csv`。
