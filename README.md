# 双权重实验 · 用动态 Y 混合 LSTM 和自注意力

这个项目研究一个问题。当模型读取不同前文时，让它自己决定使用多少循环记忆、多少注意力信息，能否更准确地预测下一个字符？

仓库包含训练与推理代码、11 份已校准的推理权重、逐次测试成绩和速度记录。推理只需要 Python 和 PyTorch。测试任务是 Tiny Shakespeare 英文字符预测，最多读取 64 个字符，输出 65 个候选概率。

## 快速试用

在已有 PyTorch 的环境里直接运行下列命令。第一条显示最后一个输入位置的预测和两个混合层的 LSTM 系数，第二条用于连续预测。

```shell
python predict_hybrid.py --model dynamic --text "The king"
python fast_hybrid.py --interactive
```

也可以将 `--model` 换为 `lstm`、`plain_drop`、`half`、`static` 或 `four`。不指定模型的 `predict_hybrid.py` 会对同一输入比较全部 11 个版本。模型文件从 [models](results/hybrid_20261225_120328_846425/models) 加载，已合入温度。每个版本按验证损失选择一份权重，报告使用四次训练的均值。

## Y 在做什么

在 [hybrid_y.py](hybrid_y.py) 中，两层都对同一输入分别计算 LSTM 分支 L 和 4 头因果自注意力分支 A。两边各做一次层归一化。动态版本对每个位置计算

$$
Y = 1 + \tanh\left(\frac{U\cdot L + V\cdot A}{\sqrt{80}}+b\right),\quad
M = \frac{Y}{2} L + \left(1-\frac{Y}{2}\right) A
$$

每层的 U、V 和 b 由 LSTM 原有两组偏置的差学习。偏置之和仍用于 LSTM 原本的门。两段偏置初始相等，故 Y 从 1 开始。Y 趋近 0 时偏向注意力，趋近 2 时偏向 LSTM。混合结果 M 进入残差连接与共享前馈层。两层的平均 LSTM 系数分别为 71.30% 和 71.28%，只代表线性混合比例。

另一个实验 [lstm_gain.py](lstm_gain.py) 给纯 LSTM 的输出乘 Y，交给层间投影和分类层。这个版本只调整传给下游的信号，内部记忆递推保持原样。

## 测试结果

所有版本都有 251,681 个参数。按验证交叉熵选权重并拟合温度，每个种子测试 111,488 个字符位置。下表为四个种子平均值。

| 模型 | 准确率 ↑ | 原始困惑度 ↓ | 校准困惑度 ↓ |
| --- | ---: | ---: | ---: |
| 原版 Transformer | 50.073% | 6.252 | 5.915 |
| 普通 LSTM | 50.656% | 5.778 | **5.611** |
| LSTM 整层输出乘 Y | 50.737% | 5.924 | 5.707 |
| 两条支路固定各半 | 51.010% | 6.028 | 5.703 |
| 每层学习固定比例 | 50.969% | 5.920 | 5.640 |
| 每个位置计算一个 Y | **51.146%** | 5.940 | 5.639 |
| 每个位置分四组计算 Y | 51.136% | 5.917 | 5.617 |

逐位置 Y 相对普通 LSTM 的准确率提升 0.490 个百分点，四次均胜。固定各半已经提升 0.354 个百分点，动态分配再提升 0.137 个百分点。相比学出固定比例，动态版准确率提升 0.177 个百分点，四次赢三次。普通 LSTM 的困惑度最低。该结果限于同一小型语料的固定划分，测试区间在多轮探索中复用过。

[逐次成绩](results/hybrid_20261225_120328_846425/scores.csv) · [配对差值](results/hybrid_20261225_120328_846425/pairs.csv) · [Y 的分布](results/hybrid_20261225_120328_846425/gates.csv) · [相同目标的前文截断实验](results/hybrid_20261225_120328_846425/context.csv) · [离线报告](results/hybrid_20261225_120328_846425/Hybrid.html)

## 为什么有时间开销

两个分支在结构上并列，当前实现沿同一 CUDA 流先运行 LSTM，再执行注意力。Y 要等两边都有结果才计算，两边都要完整运行。LSTM 还需要逐位置推进状态。CUDA Graph 减少重复提交运算的开销，保留这些依赖。

在 RTX 5090 Laptop GPU 上，复用 CUDA Graph 后，64 字符单条文本到前五个候选的中位耗时为 Transformer 0.221 ms、动态混合 0.309 ms、普通 LSTM 0.398 ms。计时不含启动与建图。输入已在 GPU 上且批量为 64 时，三者整批前向分别为 0.325、0.416、0.354 ms。

另用 [profile_hybrid_cost.py](profile_hybrid_cost.py) 对同一段 64 字符输入轮换测量 11 轮，每轮 256 次。对照在两层中只复用指定部分的预计算值，并逐项核对输出完全相等。完整混合模型中位耗时约 213 μs，复用 LSTM 支路结果约 114 μs，复用注意力结果约 154 μs，复用 Y 约 201 μs。差值有测量波动，不能简单相加。预计算只对相同输入成立，实际推理仍计算所有分支。

[固定输入诊断](benchmarks/hybrid_cost.json) · [每轮速度](results/speed_20261225_121620_845466/timings.csv) · [一致性检查](results/speed_20261225_121620_845466/checks.csv) · [离线速度报告](results/speed_20261225_121620_845466/Speed.html)

## 从源码重现实验

完整复训使用 Windows、Python 3.12 和支持 CUDA Graph 的 PyTorch。环境安装命令见文末。仅使用推理模型时无需下载训练语料。以下步骤在已安装依赖的环境中执行。

```shell
python prepare_test_data.py
python -m unittest discover
python train_duel.py
python score_duel.py
python report_duel.py
python train_hybrid.py
python score_hybrid.py
python prefix_hybrid.py
python report_hybrid.py
python benchmark_hybrid.py
python report_speed.py
python profile_hybrid_cost.py
```

数据准备脚本核对 SHA-256，下载缺失的 Tiny Shakespeare 与字母表，建立测试所需的字母划分。仓库保留推理权重，不附原始数据、虚拟环境、历次训练检查点或打包文件。Windows 也可以在准备好依赖和数据后依次双击 **run_duel.cmd**、**run_hybrid.cmd**。下文保留从字母分类到序列建模的实验记录和历史运行方式。

## 复用 CUDA Graph 的混合模型推理

运行 `.\.venv\Scripts\python.exe -X utf8 fast_hybrid.py --interactive`，在同一个进程内连续测试英文前缀。默认载入最近一轮混合模型中的 dynamic。输入为空时退出，超过 64 个字符只保留末尾 64 个。加 `--eager` 可关闭图回放。仅有 CPU 时使用普通执行。

同一长度第一次出现用普通前向，第二次录制 CUDA Graph，再次命中缓存后复用。保留 64 长度和最近三种短长度。模型参数与精度不变，录图有一次性开销。直接使用 GraphRunner 时，实例仅供同一 CUDA 流串行推理使用。

运行 `.\.venv\Scripts\python.exe -X utf8 benchmark_hybrid.py` 比较 GPU 速度并检查同一批量的完整测试集输出。再运行 `.\.venv\Scripts\python.exe -X utf8 report_speed.py` 生成 `results/speed_日期时间/Speed.html` 和 `Fast-Hybrid.zip`。报告分别列出完整前向与从输入英文到返回候选的耗时。

## LSTM 与自注意力并行，用 Y 混合

打开 `results/hybrid_日期时间/Hybrid.html` 看主表和相同预测目标的前文截断实验。`Hybrid-Y.zip` 包含报告、11 种模型的校准权重和 CPU 推理代码。示例为 `.\.venv\Scripts\python.exe -X utf8 predict_hybrid.py --model dynamic --text "The king"`。

双击 **run_hybrid.cmd** 会复用最近一次 duel 实验的 28 份权重，重训 16 份混合模型并重新校准评测。运行前需要保留完整的 duel 实验目录。新模型在 `hybrid_y.py` 中，两条分支分别计算 LSTM 和因果注意力，归一化后按 Y/2 与 1−Y/2 混合。half 固定各半，static 学习每层固定比例，dynamic 每个位置一个 Y，four 每个位置分四组计算 Y。四版均为 251,681 个参数。前文诊断固定相同的 55,744 个目标，见 `prefix_hybrid.py`。训练、评分和报告分别由 train_hybrid、score_hybrid 和 report_hybrid 脚本实现。

## LSTM 加动态 Y 与 Transformer 对照

双击 **run_duel.cmd** 重新训练 7 种模型，各 4 个种子。打开 `results/duel_日期时间/Duel.html` 查看测试准确率、困惑度、逐次差值和运行开销。`LSTM-Transformer.zip` 包含报告、推理代码和 7 个校准后的模型。比较最新结果可运行 `.\.venv\Scripts\python.exe -X utf8 predict_duel.py --text "To be, or not to be"`。

各版参数量均为 251,681。四种 LSTM 使用相同初值，先按常规更新细胞状态和隐藏向量 h，再由当前层生成 Y，用 h × Y 进入层间投影或分类。输入门两段偏置之和控制原门，差的一半用于 U，初始化时每个 Y 都是 1。

| 推理名称 | 结构 |
| --- | --- |
| lstm | 普通双层 LSTM |
| cell | 每个隐藏通道用 Yᵢ = 1 + tanh(Uᵢ hᵢ) |
| group | 分四组，每组用 Y = 1 + tanh(组内 Uᵢ hᵢ 之和) |
| whole | 每层用 Y = 1 + tanh(U · h) |
| plain_drop | 原版 Transformer |
| scale_drop | 每头动态调节注意力输出 |
| a_drop | Transformer 九处逐通道调节 |

`lstm_gain.py` 定义模型，`train_duel.py` 训练，`score_duel.py` 校准与评分，`report_duel.py` 生成报告和推理包。各模型按验证损失调度和选模。运行单独的公式、预算、梯度、因果性检查可使用 `.\.venv\Scripts\python.exe -m unittest -v test_duel`。

## 降低 Transformer 的字符困惑度

双击 **run_ppl.cmd** 运行 7 种模型、4 个随机种子的对照。每轮结果放在独立的 `results/ppl_日期时间/` 中。打开 `PPL.html` 查看数据，`Transformer-PPL.zip` 包含推理代码、校准后的模型和报告。已有完整的 memory 实验时也会复查上一轮的原版和 A。需要上一轮训练结果的对照与本次新训练的成绩分表记录。

在工作区直接测试最新完成评分的模型可以运行

```powershell
.\.venv\Scripts\python.exe -X utf8 predict_ppl.py --model delta_drop --text "To be, or not to be"
```

模型只预测 65 个英文字符，最多读取最近 64 个输入。省略 `--model` 使用按校准后验证损失选择的模型，`--folder` 可指定某次实验的 models 目录。每个版本的模型由四份权重中按验证集挑选一份，报告按全部四份计算平均值。若有上一轮结果，可指定 `previous_a` 测试原有 A 的校准版本。

- `context_head.py` 保留原版层数和宽度。delta 对每个注意力头求 Y = 1 + tanh(Q · U)，再输出 V + Y × (H − V)。H 是注意力汇总结果，V 是当前位置的值。scale 对照直接输出 Y × H。两者把冗余的 K 偏置位置用于 U，代码显式把实际 K 偏置设为零。每版均为 251,681 个参数。
- `train_ppl.py` 全程按验证交叉熵决定降学习率、恢复检查点和早停。带 drop 的版本在残差相加前加入 10% Dropout。主对照是 delta_drop 与 plain_drop。
- `calibrate_ppl.py` 在验证集拟合正温度，`score_ppl.py` 冻结校准、导出模型并评估测试集。已将温度除入读出层的权重和偏置，无需再次调整。训练检查点保留在各实验目录根部，用于推理的文件放在 models 子目录。
- `report_ppl.py` 重新生成网页和推理包。公式及稳定性检查命令为 `.\.venv\Scripts\python.exe -m unittest -v test_ppl`。

## Transformer 内部的逐通道记忆

双击 **run_memory.cmd** 从头运行 36 次训练并评分。打开 `results/memory_日期时间/Memory.html` 查看报告。结果包括两种模型预算、训练时间和显存、按种子配对的测试准确率、关闭记忆与单独关闭不同位置的验证成绩。这里的 A/B/C 是本轮的记忆规则，与早期的乘除实验分开记录。

| 方案 | 通道输出 X 在哪个位置生成 Y | 每通道可训练参数 |
| --- | --- | --- |
| A · current | Y[t] = 1 + tanh(U × X[t]) | U |
| B · lag | Y[t+1] = 1 + tanh(U × X[t]) | U |
| C · recurrent | Y[t+1] = 1 + tanh(U × X[t] + V × (Y[t] − 1)) | U、V |
| fixed | 同 C，V 固定为 0.8 | U |

每个 64 字符窗口各自重置记忆。B、C 和固定版初始 Y 为 1。所有可训练 U、V 以 0 初始化。Y 的范围为 [0,2]。两层 Transformer 的 Q/K/V、第一处归一化后送入前馈层的信号、GELU 的输出、第二处归一化后送入投影的信号以及层间投影输出都受调节。保留原版两个残差分支。

完整版本保留原版所有权重，加 1,824 或 3,648 个参数。以 `match_` 开头的版本从两层前馈输出矩阵中去掉等量连接，固定位置按行轮换，确保所有等量版本均为 251,681 个参数。等量版前向会临时还原含零项的矩阵。显存和参数文件大小分别计量。

- `memory_neuron.py` 实现各模型。`memory_scan.py` 包含逐位置参考实现和 Windows CUDA FP32 下的前向、反向计算，使用 PyTorch 自带 NVRTC 在内存中编译。
- `train_memory.py` 先校验初始化一致性，再训练。所有版本满足同一早停规则后，`score_memory.py` 重载每份权重，先核验验证分数再评测测试集。分位置关闭调节的结果只用于观察依赖。
- `report_memory.py` 可以只用 CSV 和设置重新生成网页。评分和报告脚本都可接受实验目录路径，默认读取最新的 memory 目录。
- 单独检查运行 `.\.venv\Scripts\python.exe -m unittest -v test_memory`。

## 保留旧 Z 的三种动态 Y

打开 `results/state_日期时间/State.html` 查看测试成绩、训练曲线、时间和 Y 的变化。双击 **run_state.cmd** 重新训练并评分。复跑保留历史目录。本次与 `run_neuron.cmd` 中的 X 版和 Z 版分开记录。

`state_neuron.py` 中的基本单元接收信号 X、调节系数 Y入，以及本次要更新的旧状态 (Z旧, Y旧)。先算 D = W(X ⊙ Y入) + b，再算 Z新 = Z旧 + D，输出 (Z新, Y新)。b 沿用原版偏置，可视为恒定输入的贡献。Y 默认从 1 开始，没有可训练参数。ε = 10⁻⁶。

| 配置 | Y新 的计算 |
| --- | --- |
| plain | 上一组实验的普通 Transformer，保留其原有的两处子层残差连接。 |
| unit | 采用与下列三种规则完全相同的旧 Z 加法，Y 始终为 1。用于检验动态 Y 本身的收益。 |
| agreement | 1 + 2 × Z旧 × D / (Z旧² + D² + ε) |
| energy | 1 + (Z新² − E) / (Z新² + E + ε)，E 为当前样本、当前位置的输出通道平方均值。Q、K、V 各自计算。 |
| history | 将 Y旧 + (Z新 − Z旧) / (abs(Z新) + abs(Z旧) + ε) 截断到 [0,2]。 |

旧状态沿深度传递，每个样本各自初始化，不跨批次继承。Q、K、V 各保留一份输入状态，前馈层从 96 维扩大至 384 维时复制四份。注意力输出投影和前馈收缩层把子层入口当作旧状态，取当前分支输出作为信号和 Y入。它们的残差加法只执行一次。中间的 96 维层间投影保留本层输入。65 类字符读出层从 (0,1) 开始，只用 Z新 做分类。

以下示例重现两种不同的 Z旧 和 D 产生相同 Z新、不同 Y新。

```python
import torch
from state_neuron import StateLinear

layer = StateLinear(1, 1, "agreement")
with torch.no_grad():
    layer.weight.fill_(1.)
    layer.bias.zero_()
x = torch.tensor([[1.], [-1.]])
old = torch.tensor([[2.], [4.]])
z, y = layer(x, torch.ones_like(x), old, torch.ones_like(old))
print(z, y)  # Z 均为 3，Y 分别约为 1.8 和 0.529。
```

1. `train_state.py` 按下文收敛规则配对训练 5 种模型，每种 4 个种子。初始参数逐项比对，模型运行顺序轮换。
2. `score_state.py` 检查停止轮次和选模，从硬盘重载权重，评估测试集并记录推理耗时。主结果按验证准确率选模，另按最低验证损失复核。保留主结果权重并在验证时强制 Y=1，复测关闭调节的影响。关闭后的准确率变化只衡量已训练模型对 Y 的依赖。
3. `report_state.py` 由 CSV 生成网页，无需重新训练。评分和报告脚本默认读取最新的 state 目录，也可传入明确的目录路径。单独验证计算用 `.\.venv\Scripts\python.exe -m unittest -v test_state`。

评分阶段单独测量训练显存，用种子 42、每批 64 个窗口复跑各版本的前两轮训练，记录在 `train_memory.csv`。报告列出 PyTorch 已分配显存相对语料加载后基线的峰值，排除验证过程、驱动和空闲缓存。复测不会覆盖已保存的模型。

## 双输出神经元，Y 只调节下一个神经元

打开 `results/neurons_日期时间/Neurons.html` 查看 Transformer 结果。双击 **run_neuron.cmd** 可以重跑本组实验。只看两级神经元的数值例子，可运行 `.\.venv\Scripts\python.exe dual_neuron.py`，无需训练。

`dual_neuron.py` 中的 `DualNeuron` 每行 W 对应一个输出神经元。单输入公式是 Z = w × x × Y入 + b。多输入先对 wᵢ × xᵢ × Y入ᵢ 求和，再加一次偏置。输入端默认 Y入 = 1。每次返回 `(z, y_out)`，当前神经元不把刚生成的 Y 乘回自己的 Z。

```python
import torch
from dual_neuron import DualNeuron

first = DualNeuron(1, 1, source="x")
second = DualNeuron(1, 1, source="x")
z1, y1 = first(torch.tensor([1.0]))
z2, y2 = second(z1, y1)
```

这组用固定函数 g(s) = 2 × sigmoid(s)，不为 Y 增加任何可训练参数。输入 0 时 g 为 1，正数放大，负数减弱。X 版单输入时 Y出 = g(X)，多输入时取当前样本、当前位置的各输入 g(Xᵢ) 的算术平均，再传给所有输出神经元。Z 版用各自的 Y出ⱼ = g(Zⱼ)，只通过 Z 间接依赖已有 W 和偏置。两版均保留正常反向传播。

每个 Transformer 块的 Q/K/V 投影、注意力输出投影和两个前馈线性层，以及层间投影、预测层都使用双输出神经元。Q 和 K 在打分时使用自己的 Y；V 的信号和 Y 经同一个因果注意力矩阵分别汇总，传给输出投影。残差相加、归一化和 GELU 只处理主信号，最新的 Y 直接传下去。调用 `net.forward_pair(tokens)` 可取出最终 (Z, Y)。字符分类调用 `net(tokens)` 只读最后的 Z。

三种模型都使用原版完整权重，没有分组除法或删减连接。普通版、X 版、Z 版各用四个种子，按下节的独立停止规则训练。运行 `train_neuron.py` 生成逐轮记录与权重，`report_neuron.py` 复核验证成绩、测试和生成报告。评分脚本也可传入指定结果目录。测试命令为 `.\.venv\Scripts\python.exe -m unittest -v test_dual_neuron`。

## 原版与等大小 C 各自训练至验证表现稳定

打开 `results/converge_日期时间/Convergence.html` 查看完整结果与逐种子曲线。双击 **run_converge.cmd** 在本机 CUDA 环境复跑。使用下面的 `plain` 和 `compact`，批量均为 64，各自决定停止轮次，不限制为相同训练时间。CPU 仅用于报告生成及文件操作，训练和评分需要支持 CUDA 图的显卡。

1. `converge.py` 使用相同的训练及验证划分，按种子配对，分别训练 24 个模型。前四步正常执行，之后用 CUDA 图重放完整批次，尾批单独执行。每轮记录完整验证集的准确率和交叉熵，另记录训练段前 512 个窗口的抽样损失。准确率较上次显著改善的参考值上升至少 0.05 个百分点，或损失下降至少 0.002，视作改善。连续 4 轮无明显改善，恢复验证准确率最佳时的参数和 AdamW 动量，学习率降至四分之一。两次降速后再等 6 轮无明显改善则停止。150 轮为保护上限，触及上限而未满足停止条件时不报告为收敛。
2. `score_convergence.py` 核对所有逐轮记录的停止条件与入选权重，取验证准确率最高的模型作为主结果，准确率相同优先损失更低者。同时复核验证损失最低的模型。两种结果来自同一训练轨迹，均在所有训练结束后才对保留测试文本评分。每个模型的 `_acc.f32` 和 `_loss.f32` 文件可按下文的 `build`、`restore` 方式载入。
3. `report_convergence.py` 生成离线报告。评分和报告脚本默认读取最近的收敛实验目录，亦可显式传入目录路径。每个种子使用同一语料划分，结果不代表所有数据和超参数下的最高准确率。

## C 和普通版的训练时间、训练显存及权重大小对照

在 `results/budget_日期时间/` 中打开 **Budget.html** 查看结果。双击 **run_budget.cmd** 使用本机 CUDA 环境重新校准显存、完成 60 次训练、重载 120 份权重并生成新报告。只需重建网页时，运行 `.\.venv\Scripts\python.exe report_budget.py`。加 `--replay` 会从硬盘逐个重载文件，在显卡上复算全部测试成绩。

每个架构使用相同的语料、宽度 96、窗口长度 64、AdamW 和四个种子，包含下列五种配置。目标是分别观察实际权重字节数、每批数据量与训练显存的影响。

| 配置 | 批量 | 可学习权重 |
| --- | --- | --- |
| plain | 64 | 原版 |
| split | 64 | 完整 C，增加 384 个 FP32 权重 |
| compact | 64 | 等大小 C，移除 384 个层间连接，为调节参数腾出相同字节 |
| split_matched | 按实测显存校准 | 完整 C |
| compact_matched | 按实测显存校准 | 等大小 C |

`budget_model.py` 中的等大小 C 将层间投影的第 i 行从第 i 列开始循环去掉 4 列，每行保留 92 个权重。训练中重建稠密矩阵，计入该操作的耗时和显存。生成位置索引的规则固定，不占权重文件空间。这个版本同时改变了层间连接结构，完整 C 保留作参考。

`compare_budget.py` 使用 192 MiB 的 PyTorch CUDA 分配器上限。针对同一架构，先测普通版批量 64 的已分配显存峰值，再从校准批量中选择不超过该值且最接近的一档。记录的峰值包含常驻语料、模型、激活、梯度、优化器与临时工作区，排除驱动和空闲缓存。另保存包含空闲缓存的分配器预留峰值。不同设备的校准批量及耗时可能变化。

训练 3 轮和训练 5 秒的读数来自同一条轨迹。本组实验用预算截止时的权重，训练过程不额外验证选模。计时包含样本打乱、训练、同步及期间的参数备份，排除初始化、预热、测试和文件写入。每次都从磁盘恢复 FP32 参数并逐个核对。请在本组结果内比较，不要混用早先按验证损失选模的读数。

下例从结果目录加载一个模型。原始 `.f32` 文件只包含连续的浮点权重，必须配套对应的结构和配置使用。

```python
import json
from pathlib import Path
from budget_model import build, restore

folder = max(Path("results").glob("budget_*"))
config = json.loads((folder / "config.json").read_text(encoding="utf-8"))["config"]
model = build("transformer", "compact", config, seed=0)
restore(model, folder / "transformer_compact_matched_42_5s.f32").eval()
```

## RNN、LSTM、Transformer 的下一个字符预测

打开 `results/sequence_日期时间/Sequence.html` 查看 12 种组合的结果。双击 **run_sequence.cmd** 用项目的 CUDA 环境重新跑 48 次训练、复核模型、测量推理并生成新报告。复跑不覆盖之前的实验。只需重建报告时，可运行 `.\.venv\Scripts\python.exe report_sequence.py`。报告和推理脚本均默认读取最新的序列实验目录，也可传入目录路径。

- 语料来自 [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt)，原始文本已保存到 `data/tinyshakespeare.txt`。按原文顺序切为训练、验证、测试三段。词表只从训练段生成，覆盖 65 个字符。每个窗口最多看到 64 个字符，目标为向后移动一位的原文。窗口独立，循环状态在窗口起点清零，Transformer 使用因果掩码。每个测试字符位置仅计一次。
- 每种架构共用两层宽度为 96 的网络、层间线性投影和字符预测层。RNN 使用 tanh，LSTM 使用标准门控，Transformer 为 4 头自注意力、384 维前馈层与可学习位置编码。普通版不产生 Y。A、B、C 在层间投影和预测层调节有效权重，按当前时间步的隐藏输出计算 Y。循环权重和注意力内部投影不参与调节。B 每条样本、每个时间步、每个投影各生成一个标量。C 使用固定的输出分组和 0.25 的 Y 下限。
- 固定 3 轮为 654 次更新，另取 5 秒内读数。两者使用同一训练轨迹，均按预算内验证损失最低的检查点测试。每轮内每 50 步和轮末计算完整验证集。计入打乱、前后向、AdamW、验证、权重备份与同步，排除预热、测试和写盘。四个种子为 42、11、22、33，同架构各模式的运行顺序轮换。准确率越高越好，字符困惑度越低越好。
- `sequence_model.py` 定义模型。`compare_sequence.py` 执行训练和选模，保留各次 3 轮预算内的最佳权重。`profile_sequence.py` 复核这 48 个模型并测完整窗口的前向耗时。`report_sequence.py` 从轨迹复核 96 条训练读数和 96 条推理记录，生成 `summary.csv` 和网页。各架构的参数规模不同，应优先看同一架构内的配对差。

如需恢复原始语料，在项目目录执行以下命令，脚本会在训练前校验内容。

```powershell
Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt' -OutFile .\data\tinyshakespeare.txt
```

## 比较 A、B、C 的资源消耗

在 `results/abc_日期时间/` 打开 **ABC.html**，可查看普通网络和三个双权重版本的准确率、更新步数、推理耗时和显存。双击 **run_abc.cmd** 可在本机重新测试。每次复跑均新建结果目录。完整对照需要支持 BF16 的 CUDA 显卡，单独训练可用 CPU。

三种模式都在处理本次输入时计算 Y。第一层保持普通计算，从第二层开始调节权重。不同样本各自计算 Y，原始 W 保持不变，偏置只加一次。

| 菜单 | 模式 | Y 的来源和用法 |
| --- | --- | --- |
| 1 | A · dynamic | 每个隐藏神经元生成一个 Yᵢ = 2σ(aᵢzᵢ+cᵢ)，它发出的所有连接均乘 Yᵢ。 |
| 6 | B · shared | 整个隐藏层对每条样本只生成一个 Y = 2σ(aᵀz+c)，下一层的全部连接都乘这个数。 |
| 7 | C · split | 按 A 的方法生成 Yᵢ，下限为 0.25。下一层前半输出对应的连接乘 Yᵢ，后半除以 Yᵢ，奇数时前组多一个。 |

C 的分组固定，字母输出层 A～M 和 N～Z 分属两组。实际计算分别把 X × Y、X ÷ Y 送入两组，避免按样本创建权重矩阵。两次矩阵乘法各处理部分权重，除法、拆分和拼接会产生额外开销。这组对照没有尝试重新排列类别或学习分组。

```powershell
# 独立训练 B 或 C，默认批量 128，训练 20 轮
.\run.cmd --dataset letters --size 14000 --mode shared
.\run.cmd --dataset letters --size 14000 --mode split

# 复核最近一次 ABC 实验并重新生成报告，无需重训或联网
.\.venv\Scripts\python.exe report_abc.py
```

完整实验由三个脚本组成。计时方法沿用 [TIME_README.md](TIME_README.md)，模型组合和位置轮换按本次四种模式执行。

1. `compare_abc.py` 在四档数据和四个种子上运行四种模式，共 64 次训练，保存 1、3、5 秒和 20 轮读数。每条轨迹以验证损失选模，保存 14,000 条数据的 20 轮预算内最佳模型。用 `model.DualMLP(**配置, mode=模式)` 实例化后，可通过 `load_state_dict` 载入这些 PT 权重。配置见结果目录的 `config.json` 中的 `config`。
2. `profile_abc.py` 复查上述模型命中数，另外测试已训练的字母网络和随机 4096 × 4096 单层投影的推理耗时。输入已驻留显存，计时包含 Y 的计算。模型采用 PyTorch 即时执行，每轮预热 60 次，计时 300 次，重复 8 轮。单层实验未运行完整语言模型。
3. `report_abc.py` 从原始验证记录核对时间与选模，再生成表格和网页。后两个脚本默认使用最近一次 ABC 目录，也可传入明确的结果目录路径。

本机额外测试了 B 的两种等价点积写法。默认用线性层，若需要减少单条推理时的临时显存，可在载入 B 的权重后设置如下。这个开关不改权重，重新创建模型时恢复默认值。不同设备的速度和临时工作区会有差异，复测数据见 `shared_memory.csv`。

```python
net.eval()
for gate in net.gains:
    gate.use_sum = True
```

## 第一次运行

1. 数据集输入 **4**，选择英文字母识别。
2. 训练条数输入 **500**，熟悉流程后可换成 2000、8000 或 14000。
3. 模型输入 **1** 运行动态双权重，输入 **2** 运行独立双参数，输入 **5** 对比普通与动态网络。
4. 训练轮数直接回车采用 20 轮，也可以输入 100。看完结果后按任意键关闭。
5. 每次运行都会在 `results` 新建目录。CSV 记录每轮损失和验证准确率，PT 文件保存验证损失最低时的权重、模型配置和测试结果。

电脑上的项目已经有独立的 `.venv`。如果 VS Code 已经选过其他解释器，按 Ctrl+Shift+P，执行 Python: Select Interpreter，选择项目中的 `.venv\Scripts\python.exe`。新终端可以直接用下面的命令，不需要修改系统设置。

```powershell
# 手算单神经元，看 2 × 0.5 × 3 + 1 等于多少
.\.venv\Scripts\python.exe model.py

# 训练 2000 条字母数据，双权重版和普通版使用相同初值及批次顺序
.\run.cmd --dataset letters --size 2000 --mode compare --epochs 20

# 使用 14000 条，切换到独立的 W 和 Y，每一批都更新两组参数
.\run.cmd --dataset letters --size 14000 --mode static --epochs 20

# 运行自动检查，验证计算、梯度和分组
.\.venv\Scripts\python.exe -m unittest -v
```

## 读懂模型

先看 **model.py** 中的 `DualLinear.forward`。一条连接的计算为 **z = w × y × x + b**。多个输入时，每项先计算 wᵢ × yᵢ × xᵢ，所有项相加，最后加一次偏置 b。真实的字母答案在程序里叫 target。

| 菜单 | 模式 | y 怎么来 |
| --- | --- | --- |
| 1 | dynamic | 第一层取 1。之后从前一层激活前的 z 生成 y = 2 × sigmoid(a × z + c)，a 和 c 参与训练。 |
| 2 | static | 每条连接有独立的 w 和 y，y 从 1 开始，两者都参与训练。 |
| 3 | carry | 除了 z，还使用前一层的 y。设 u = sigmoid(az+c)，v = sigmoid(dz+e)，新 y = 2u + (1−u−v) × 旧 y。 |
| 4 | plain | 固定 y = 1，作为普通全连接网络的对照。 |
| 5 | compare | 分别训练第 4 和第 1 种，显示它们的测试准确率差。 |
| 6 | shared | B 每条输入在每个隐藏层生成一个 Y，所有连接共用。 |
| 7 | split | C 每个神经元生成一个 Y，按下一层的输出位置分组乘除。 |

动态模式下，主分支计算 x下一层 = f(z)，调节分支用同一个 z 计算 y下一层。每批数据重新从 y = 1 开始。静态版的 W 和 Y 可合并为一个有效权重 W ⊙ Y，独立参数改变了训练方式，单层仍然是仿射变换。动态版的 y 可以随样本而变。

**train.py** 的 options() 里集中写了所有可调参数和中文说明。先试 `--activation gelu` 切换激活函数，或用 `--width 128` 增加隐藏层宽度。一次只改一个设置便于比较。

## 数据从哪里来

- [UCI Letter Recognition](https://doi.org/10.24432/C5ZP40)，Slate, D. (1991)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本项目从 [GitHub 镜像](https://github.com/stedy/Machine-Learning-with-R-datasets/blob/master/letterdata.csv) 取得 CSV。[字段说明](https://archive.ics.uci.edu/ml/machine-learning-databases/letter-recognition/letter-recognition.names)。
- 原始文件 `data/letterdata.csv` 有 20,000 行数据，第一列是字母，后面是 16 个 0～15 的数值特征，没有原始图片。镜像文件 Git blob ID 为 `8538c6c4eb9da959fc685e0b289e7be6843bd0a2`。
- **prepare_letters.py** 检查并剔除 1,332 条重复记录，将答案移到最后一列，再分层抽样。运行会重建 `data/letters/` 中的六份派生表。训练集四档互相嵌套，验证和测试输入与训练集没有交集。此划分不同于 UCI 页面举例的 16,000 / 4,000 划分。
- **datasets_local.py** 在每档训练集上单独计算标准化参数，再用于对应的验证集、测试集。字母 A 对应类别 0，Z 对应 25。

| 文件 | 行数 | 用途 |
| --- | ---: | --- |
| train_500.csv | 500 | 快速练习 |
| train_2000.csv | 2,000 | 调试和观察训练损失 |
| train_8000.csv | 8,000 | 比较不同样本量 |
| train_14000.csv | 14,000 | 最大训练集 |
| validation.csv | 2,000 | 选择验证损失最低的轮次 |
| test.csv | 2,668 | 选定模型后测准确率 |

## 本机对比记录

| 训练条数 | 普通网络 | 动态双权重 | 多答对 |
| ---: | ---: | ---: | ---: |
| 500 | 42.65% | 44.42% | 47 |
| 2,000 | 71.44% | 74.59% | 84 |
| 8,000 | 86.21% | 88.01% | 48 |
| 14,000 | 90.14% | 92.05% | 51 |

两层隐藏层，宽度 64，ReLU，Adam，学习率 0.001，批量 128，每组 20 轮，种子 42。普通版有 6,938 个参数，动态版有 7,194 个。相同轮数下，大数据组的更新步数更多。以上是单次观察，不能据此推断普遍优势。

## 其他数据与重建环境

本机也可选 scikit-learn 自带的鸢尾花、细胞核特征和手写数字，以及已在本机整理的 CIFAR-10。森林覆盖数据需要另外联网下载，本次未下载成功。离线压缩包只附字母原表、六个划分和字母实验记录，不包含其他数据集、本机虚拟环境或显卡驱动。

只有换电脑或丢失虚拟环境时才需要重建。原环境使用 Windows Python 3.12.10 和 PyTorch 2.15.0+cu132，依赖版本记录在 requirements-win-lock.txt。以下命令需要 Python 3.12 和网络。

```powershell
# 在新电脑的解压目录创建独立环境
py -3.12 -m venv .venv
# 按本机版本安装 CUDA 版。需要对应版本的软件源和兼容的 NVIDIA 驱动
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu132 -r requirements-win-lock.txt
# 如果只需在 CPU 上运行，可在新的空环境里改用这条安装命令
# .\.venv\Scripts\python.exe -m pip install torch torchvision numpy pandas scikit-learn
```
