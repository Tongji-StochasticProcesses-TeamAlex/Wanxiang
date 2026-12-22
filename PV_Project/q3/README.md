# 第三题 · 离线评测

本目录可以单独运行，主程序为教师原版 `run.py`，预测程序为 `solution.py`。`baseline.py` 保留教师原始岭回归供对照。输入数据为随包的 `train.csv`，共 105,120 行。Python 3.12.4、NumPy 1.26.4、pandas 2.1.4、SciPy 1.15.3、scikit-learn 1.6.1、threadpoolctl 3.6.0 已在 Windows CPU 上验证。完整版本见本目录 `requirements.txt`。

## 公开验证

在本目录执行下列命令。

~~~bash
python -m pip install -r requirements.txt
python run.py
~~~

驱动拟合 1 月 1 日至 11 月 29 日的数据，以 12 月 7、15、23、31 日为目标。默认输出如下。

~~~text
SeasonalNaive validation nMAE = 2.4727%
solution validation nMAE = 1.2533%
~~~

同一批样本上，原始岭回归为 1.8383%。在项目根目录运行 `python analysis/check.py` 可以复核两种模型及样本顺序。该检查不参与评分。

## 接口和信息范围

- `fit(train)` 仅在传入的表中估计日照曲线、状态分布、转移概率、辐照校准参数和分站功率曲线。高斯混合模型初始化 3 次，随机种子为 42。
- `predict(models, history, forecast)` 接收同站 672 行历史与 96 行预测日预报。以昨日实测辐照归纳状态先验，再用次日气象预报的水平与变化幅度更新状态。每个时间点取混合分布中位数，换算功率后按预报原行序返回形状为 `(96,)` 的有限 MW 数组。
- 同一规则用于所有样本。预测不读取目标日实测气象或功率，不修改已拟合的模型，不在不同样本之间共享测试信息。保留原始 CSV 的数值精度。

## 文件模式

若已有教师格式的样本目录，其中应有 `history.csv` 和 `forecast.csv`，均包含 `case_id`。在本目录运行以下命令，将 `CASE_DIR` 替换为样本目录路径。

~~~bash
python run.py CASE_DIR prediction.csv
~~~

输出列为 `case_id,time,prediction_mw`。文件模式使用公开训练表拟合。正式盲测每个场站有 12 个互不重叠的样本。程序无需联网。
