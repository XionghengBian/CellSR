# CellSR 学生研究版

从数据中搜索候选公式，再检查多个任务是否支持同一组物理参数。本包取自 CellSR 的 cellsr 共享核心，保留四个模拟场景及其依赖。未收录 CellSR2、ConfSR、真实应用数据、论文和完整实验流程。

## 第一次运行

克隆仓库或下载并解压后，在包含 main.py 的仓库根目录打开终端。推荐使用已验证的 Python 3.13（本次为 3.13.9）。首次安装依赖需要联网。Windows PowerShell 可依次执行

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe quickstart.py
.\.venv\Scripts\python.exe main.py --data bounce_demo.csv --population-size 40 --generations 1 --top-k 3 --seed 1
.\.venv\Scripts\python.exe -m pytest -q
~~~

macOS 或 Linux 用 python3 创建环境，再将上面的解释器路径换成 .venv/bin/python。下文的 python 均指虚拟环境中的解释器。

1. quickstart.py 用 80 个点学习 y = 3x² − 2，再用区间 [2.1, 3] 上的 20 个新点检查外推。square(x) 表示平方。无噪声示例的外推均方误差应接近零。
2. main.py 读取随包提供的 900 行模拟轨迹。先看各任务的候选式，再看末尾的 g_consensus 和 restitution，参考值分别为 9.8 和 0.8。浮点末位可能不同。
3. tests 目录包含 45 项测试。修改搜索或评分逻辑前后各跑一次。

## 换场景与数据

省略 --data 时自动生成模拟数据。将下面的场景名替换为 bouncing_ball（弹跳球）、droplet_interface（液滴界面）、pde_benchmark（Burgers 方程）或 sph_fluid_solid（流固耦合）。

~~~bash
python main.py --scenario pde_benchmark --population-size 40 --generations 1 --top-k 3 --seed 1
python main.py --help
~~~

要试验测量噪声，可以单独生成一份 CSV。使用新文件名以保留基准数据。

~~~bash
python generate_bounce_data.py --noise 0.01 --seed 42 --output noisy.csv
python main.py --data noisy.csv --population-size 40 --generations 1 --top-k 3 --seed 1
~~~

弹跳球数据按 bounce_demo.csv 的表头组织。t 为时间，y 为高度，v 为速度，track_id 区分轨迹，window_id 区分环境，series_id 标识窗口内的轨迹。碰撞前后的速度列在非事件点可留空。其他场景的字段见对应适配器的 prepare 方法。普通表格回归可从 quickstart.py 改起，用 pd.read_csv 读取训练集，在 static_relation 中指定输入列和目标列，另留独立测试集。

## 从哪里开始改

| 研究问题 | 先读的文件 | 建议的第一个实验 |
| --- | --- | --- |
| 搜索预算影响外推吗？ | quickstart.py、cellsr/search.py、cellsr/expression.py | 固定种群大小，改变 generations，记录外推误差与公式复杂度 |
| 多个任务得到的参数一致吗？ | cellsr/adapters/bouncing_ball.py、cellsr/coupling.py、cellsr/ecology.py | 改变噪声，比较各任务估计与共享参数的误差 |
| 环境变化后能否重新适应？ | cellsr/population.py、main.py | 加 --demo-changing-g，分别配合 --plasticity 和 --no-plasticity 运行，按窗口比较估计值 |
| 如何加入新物理场景？ | cellsr/tasks.py、cellsr/adapters/、main.py | 仿照已有适配器实现数据准备、任务构建和结果解释，注册到 SCENARIOS 并添加已知真值测试 |

做对照实验时每次只改一个因素，两组使用相同的一组随机种子。记录命令、数据划分、误差、复杂度和耗时。按完整轨迹或时间窗口留出测试数据，避免同一条轨迹的相邻点泄漏。训练误差低并不能证明方程唯一，结论还需检查量纲、外推和噪声敏感性。

