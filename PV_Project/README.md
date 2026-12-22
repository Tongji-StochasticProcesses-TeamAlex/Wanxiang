# 次日光伏功率预测

随机过程期末小组实验

小组账号为 [Tongji-StochasticProcesses-TeamAlex](https://github.com/Tongji-StochasticProcesses-TeamAlex)。[小组 Fork](https://github.com/Tongji-StochasticProcesses-TeamAlex/Wanxiang) 基于[明月·万象路线 B](https://github.com/SLAI-wanxiang-automl/Wanxiang/tree/065315cc5542dcdc6963332a47c5f21e691dbae8)。成员与具体分工见 [report.pdf](report.pdf) 首页。

## 目录

| 路径 | 用途 |
|---|---|
| [report.pdf](report.pdf) | 实验报告，按三道题的顺序组织 |
| [presentation.pptx](presentation.pptx) | 课堂汇报，含研究思路、算法设计、实验结果与结论 |
| [q12/](q12/) | 前两题的复现脚本、上游示例及 PVOD 数据 |
| [q3/](q3/) | 第三题独立评分入口、提交模型、公开训练数据和教师基线 |
| [analysis/](analysis/) | 第三题的时间划分、模型对比、消融和稳健性分析。评分时无需运行 |
| [requirements.txt](requirements.txt) | 全部 Python 实验使用的依赖版本 |
| [tex/](tex/) | 报告 LaTeX 源文件与已生成的矢量图 |

在仓库根目录执行 `cd PV_Project`。下文的项目根目录均指 `PV_Project/`，各组命令从此处开始执行。以下命令适用于已经激活的 Python 3.12 环境。实验在 Windows x64、Python 3.12.4、CPU 上复核。安装好依赖后，所有预测和分析均可离线运行，不需要 GPU、外部 API 或模型权重。

## 只运行第三题

~~~bash
cd q3
python -m pip install -r requirements.txt
python run.py
~~~

若已安装项目根目录的完整依赖，可跳过这次安装。教师原始脚本使用相对路径读取 `train.csv`，因此运行位置是 `q3/`。不需要先运行前两问或额外分析。详细接口和文件模式见 [q3/README.md](q3/README.md)。

## 从根目录复现三题

~~~bash
python -m pip install -r requirements.txt
python q12/reproduce.py
python analysis/reproduce.py --all
python analysis/check.py
cd q3
python run.py
~~~

### 第一、二题

输入为 `q12/energy-expert/dataset/PVOD/station00.csv`。复现入口用当前 Python 解释器运行上游路线 B 的 `examples/pvod_models_pipeline.py`，再运行同窗口的天气比较和成对消融。原生搜索种子 0，绘图抽样种子 42。预测跨度、步长和日周期均为 96。脚本将中间结果、图件和表格写到 `q12/results/`。

| 核对文件 | 对应内容 |
|---|---|
| `q1_comparison.csv`、`q1_window.pdf` | 验证排名、测试 MAE 和 RMSE、首个测试窗口 |
| `q2_scenarios.csv`、`q2_nwp_ablation_summary.csv` | 分场景比较、固定岭回归结构的预报消融 |
| `q2_case_scores.csv`、`q2_case.pdf` | 高误差窗口的功率与辐照片段 |

第一题 AutoRidge 测试 MAE 为 0.3504，前日同刻法为 0.3727。第二题预报变化较大的 21 个窗口中，加入预报后有 17 个窗口的 MAE 降低。

### 第三题

`q3/solution.py` 是唯一评分模型。时序验证只在每一折的训练部分拟合。预测时只访问同站单个样本，训练与预测均不读取任何外部测试文件。三分量高斯混合初始化 3 次，模型及分块重抽样随机种子为 42。

从根目录执行 `python analysis/reproduce.py` 可单独复现主结果。加 `--all` 后还会执行附加检验。若内存有限，可将主评估的并行度设为 `--jobs 1`。所有分析均使用 `q3/train.csv`。结果清单见 [analysis/README.md](analysis/README.md)。

默认四日复核的三站平均 nMAE 为 1.2533%，7 月底冻结后对 8–11 月全部日期的 nMAE 为 1.8308%。这两个结果均来自公开数据，正式盲测另由教师进行。

## 重新编译报告

PDF 已随包提供。若需重新编译，在安装了中文支持、Fandol 字体和 TikZ 的 TeX Live 环境中进入 `tex/`，用 XeLaTeX 连续运行两次。构建时无需 Python 和网络。

~~~bash
cd tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
~~~

生成的 `main.pdf` 对应根目录的 `report.pdf`。图件已在源码目录内。
