# Dynamic Y Fusion

**[动态门控如何影响字符预测？等参数量下 LSTM 与自注意力的融合实验](paper/README.md)**

[论文 PDF](output/pdf/dynamic-y-fusion.pdf) · [模型下载](https://github.com/Zhaottth/dynamic-y-fusion/releases/tag/v1.0.1) · [历史实验](https://github.com/Zhaottth/dynamic-y-fusion/releases/tag/v1.0.0) · [复现脚本](verify_paper.py) · [引用](CITATION.cff) · [许可说明](NOTICE.md)

这个项目研究一个问题。当模型读取不同前文时，让它自己决定使用多少循环记忆、多少注意力信息，能否更准确地预测下一个字符？

仓库包含训练与推理代码、44 份原始检查点、11 份已校准的推理权重、逐次测试成绩和速度记录。推理只需要 Python 和 PyTorch。测试任务是 Tiny Shakespeare 英文字符预测，最多读取 64 个字符，输出 65 个候选概率。

![Dynamic Y Fusion 混合块](paper/figures/block.svg)

## 快速试用

在已安装 PyTorch 的环境中克隆项目并运行以下命令。`predict_hybrid.py` 显示最后一个输入位置的预测和两个混合层的 LSTM 系数，`fast_hybrid.py` 用于连续预测。

```shell
git clone https://github.com/Zhaottth/dynamic-y-fusion.git
cd dynamic-y-fusion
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

所有版本都有 251,681 个参数。按验证交叉熵选权重并拟合温度，每个种子测试 111,488 个字符位置。下表节选七个模型，数值为四个种子的平均值。[论文表 1](paper/README.md) 列出全部 11 个模型和准确率标准差。

| 模型 | 准确率 ↑ | 原始困惑度 ↓ | 校准困惑度 ↓ |
| --- | ---: | ---: | ---: |
| Transformer 基线 | 50.073% | 6.252 | 5.915 |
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

## 无需重训即可复核

```shell
python verify_paper.py
python prepare_test_data.py --text-only
python verify_paper.py --rescore
```

第一条仅需 Python 标准库，读取归档记录并核对 [55 份权重的 SHA-256](paper/weights.sha256)。后两条准备 [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt)，从 [28 份基准检查点](results/duel_20261225_114941_429102) 和 [16 份融合检查点](results/hybrid_20261225_120328_846425) 重新拟合温度并计算测试成绩。原环境使用 CUDA。其他设备可以指定 `--device cpu`，底层算子和浮点差异可能影响严格一致性检查。

## 从源码重现实验

完整复训使用 Windows、Python 3.12 和支持 CUDA Graph 的 PyTorch。[环境安装命令与早期实验记录](EXPERIMENTS.md) 包括 Windows 依赖安装步骤。仅使用推理模型时无需下载训练语料。以下步骤在已安装依赖的环境中执行。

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

数据准备脚本核对两个公开数据文件的 SHA-256，字母数据用于早期实验的单元测试。主实验只使用 Tiny Shakespeare。原始数据、虚拟环境和账号配置均不随项目发布。复训会新建带时间戳的结果目录，复核脚本始终读取论文所用的归档目录。

## 引用与许可

研究报告作者为 **赵天豪（zhaotianhao）**。[排版说明](paper/BUILD.md) 提供 PDF 和 SVG 的生成方式。[实验记录](EXPERIMENTS.md) 保留了从单神经元增益到动态门控的探索过程。

原创代码与模型权重采用 [MIT](LICENSE)。论文、原创图表及实验报告采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，允许署名商用和改编。第三方资料保留原许可。详见 [许可范围与署名示例](NOTICE.md)。
