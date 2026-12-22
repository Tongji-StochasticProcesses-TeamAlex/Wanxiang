# 第三题复核实验

`q3/solution.py` 为唯一提交算法。本目录只用于报告复核，评测代码不会导入本目录。输入来自相邻的 `q3/train.csv`，不依赖外部压缩包或额外下载。

在项目根目录安装 `requirements.txt` 后，运行下列命令。

~~~bash
python analysis/reproduce.py --all
python analysis/check.py
~~~

不加 `--all` 时，只计算时间切分、基线、主要消融及分块重抽样。各项输出和日志均写到 `analysis/results/`。附加实验按顺序执行，最后的 `drivers.py` 会核对先前生成的评分结果。随机种子为 42，重抽样以日期为单位保留同日三个站的配对关系。

| 报告项目 | 脚本 | 结果文件 |
|---|---|---|
| 主结果和消融 | `evaluate.py` | `daily.csv`、`summary.csv` |
| 四日与十二日抽样 | `evaluate.py` | `four_dates.csv`、`twelve_dates.csv` |
| 开发期方法比较 | `development.py` | `development.csv` |
| 功率转换和误差归因 | `conversion.py` | `conversion/monthly.csv`、`conversion/diagnostics.csv` |
| 天气切换、温差与误报 | `events.py` | `changes/event_summary.csv`、`changes/paired_intervals.csv` |
| 日均功率突变 | `power_jump.py` | `power/power_summary.csv` |
| 极端误差与先验强度 | `tail.py` | `policies/summary.csv` |
| 预报舍入压力测试 | `precision.py` | `precision/summary.csv` |
| 七天历史的前向递推 | `forward.py` | `markov/markov_summary.csv` |
| 分类诊断与额外信息 | `drivers.py` | `latent/diagnosis.csv`、`latent/summary.csv` |
| 输入顺序和模型一致性 | `check.py` | 终端输出 |

表中 `original` 指小组基础树模型，`ridge` 是原始学生包岭回归，`state` 是本次提交模型。第 3.2 节更早的探索结果引用小组仓库的[阶段记录](https://github.com/Tongji-StochasticProcesses-TeamAlex/Wanxiang/tree/355d29d638a2b96d8f61002fd2a28e794d087f9d/coursework)，同一行内按相同目标日比较。

8–11 月逐月和 7 月底冻结两组复用了目标日期。默认 12 月验证训练至 11 月 29 日，突变分析和七日递推固定在 7 月底训练完成。事后类别、实测辐照替换等对照只解释误差，不用于正式预测。额外信息检验分两步，四组信息分别修正转移概率，六组信息分别用岭回归修正类内日均偏差，训练参数均固定。

需要重绘报告第三题图件时，可在完整复核后执行 `python analysis/figures.py`。输出在 `analysis/results/figures/`，需要系统中有 Microsoft YaHei、Noto Sans CJK SC、PingFang SC 或 SimHei 之一。报告编译直接使用已附图件，无需重绘。
