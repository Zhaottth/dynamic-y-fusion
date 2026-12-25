"""使用方法：在项目目录执行 .venv/Scripts/python.exe compare_time.py。
加 --matched 运行同参数量对照，默认使用原版普通网络。
用相同的训练轨迹比较固定时间和固定轮数。结果写入 results/time_日期时间，不会覆盖旧记录。
"""
import argparse
import csv
import json
import math
import time
from datetime import datetime

import torch
from torch.nn import functional as F
from datasets_local import ROOT, SPLIT_SEED, load_splits
from model import DualMLP, split_linear
from prepare_letters import SIZES

SEEDS = (42, 11, 22, 33)   # 同一随机种子配对比较；偶数个种子方便平衡先后顺序。
SECONDS = (1, 3, 5)         # 在这几个时刻读数，最后一项为主要时间预算（秒）。
EPOCHS = 20                 # 另一组比较固定轮数，每轮完整遍历训练集。
BATCH = 128                 # 和原实验一致，末批保留。
LR = 0.001                  # 两边用同样的 Adam 学习率。
CHECK = 10                  # 每隔最多 10 步检查一次，两边用同一规则，每轮结束也检查。
CONFIG = dict(inputs=16, classes=26, width=64, depth=2, activation="relu")


class ChannelAffine(torch.nn.Module):
    """每个隐藏神经元学习一个固定缩放和偏移，初值为 1 和 0。"""
    def __init__(self, width):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(width))
        self.shift = torch.nn.Parameter(torch.zeros(width))

    def forward(self, x):
        return self.scale * x + self.shift


class MatchedMLP(DualMLP):
    """增加与动态版等量的参数。固定仿射变换在推理时可合并进下一层权重和偏置。"""
    def __init__(self):
        super().__init__(**CONFIG, mode="plain")
        self.affine = torch.nn.ModuleList(
            ChannelAffine(CONFIG["width"]) for _ in range(CONFIG["depth"])
        )

    def forward(self, x):
        for layer, affine in zip(self.layers, self.affine):
            x = affine(self.f(layer(x)))
        return self.layers[-1](x)


def make_model(seed, mode):
    # 两边初始化相同的 W 和 b，调节参数初值为 0，使起步时 y 为 1。
    torch.manual_seed(seed)
    if mode == "affine":
        return MatchedMLP().cuda()
    return DualMLP(**CONFIG, mode=mode).cuda()


def forward(model, x):
    # 两边都省去恒等运算 x × 1，避免给普通模型增加无用计算。
    # 复用项目的线性层参数、激活函数和调节模块。计时前后与原版核对输出。
    if isinstance(model, MatchedMLP):
        # 仅相同参数量的对照走这个分支；对两个模型均省略固定的乘 1。
        for layer, affine in zip(model.layers, model.affine):
            x = affine(model.f(F.linear(x, layer.weight, layer.bias)))
        output = model.layers[-1]
        return F.linear(x, output.weight, output.bias)
    if model.mode in ("static", "carry"):
        return model(x)
    y = None
    for i, layer in enumerate(model.layers):
        if y is None:
            z = F.linear(x, layer.weight, layer.bias)
        elif model.mode == "split":
            z = split_linear(x, y, layer.weight, layer.bias)
        else:
            z = F.linear(x * y, layer.weight, layer.bias)
        if i == len(model.layers) - 1:
            return z
        x = model.f(z)
        if model.gains:
            y = model.gains[i](z, 1.0)


def update(model, optimizer, x, target, rows):
    # 每个批次做一次完整的前向、反向和参数更新。
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(forward(model, x[rows]), target[rows])
    loss.backward()
    optimizer.step()


def warm_up(data, mode):
    # 用独立模型预热。正式实验重新建模型、优化器和随机数生成器。
    x, target = data[0]
    model = make_model(0, mode)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(3):
        for rows in torch.arange(len(x), device="cuda").split(BATCH):
            update(model, opt, x, target, rows)
    with torch.no_grad():
        for a, b in data[:2]:
            torch.testing.assert_close(forward(model, a[:2000]), model(a[:2000]))
            F.cross_entropy(forward(model, a), b).item()
    torch.cuda.synchronize()


def run(data, seed, mode, position, folder, *, save_epochs=False):
    (x, target), (vx, vt), (tx, tt) = data
    model = make_model(seed, mode)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    steps_per_epoch = math.ceil(len(target) / BATCH)
    fixed_steps = EPOCHS * steps_per_epoch
    # 时间档只接纳截止前完成验证和权重备份的检查点，固定轮数档只比较每轮末尾。
    budgets = [f"{n}s" for n in SECONDS] + [f"{EPOCHS}epochs"]
    best, last, trace = {}, {}, []
    step = seen = 0
    elapsed = 0.0
    torch.cuda.synchronize()
    start = time.perf_counter()
    while elapsed < SECONDS[-1] or step < fixed_steps:
        indices = torch.randperm(len(target), device="cuda", generator=gen)
        for rows in indices.split(BATCH):
            model.train()
            update(model, opt, x, target, rows)
            step += 1
            seen += len(rows)
            end_epoch = step % steps_per_epoch == 0
            if not end_epoch and (step % steps_per_epoch) % CHECK:
                continue
            model.eval()
            with torch.no_grad():
                val = F.cross_entropy(forward(model, vx), vt).item()
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            torch.cuda.synchronize()  # 等 GPU 完成，避免把提交指令的时间当作实际训练时间。
            elapsed = time.perf_counter() - start
            if not math.isfinite(val):
                raise RuntimeError("验证损失无效")
            trace.append((step, seen, elapsed, val))
            eligible = [f"{n}s" for n in SECONDS if elapsed <= n]
            if end_epoch and step <= fixed_steps:
                eligible.append(budgets[-1])
            for key in eligible:
                last[key] = (step, seen, elapsed)
                if key not in best or val < best[key][0]:
                    best[key] = (val, step, elapsed, state)
            if elapsed >= SECONDS[-1] and step >= fixed_steps:
                break
    # 所有时间预算均已冻结，此时才读测试集。测试、磁盘写入不占训练时间。
    stem = f"{len(x)}_{seed}_{mode}"
    with (folder / f"{stem}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "samples_seen", "seconds", "val_loss"])
        writer.writerows(trace)
    results = []
    for key in budgets:
        if key not in best:
            raise RuntimeError(f"{key} 内没有完成有效验证，请检查显卡负载。")
        val, chosen, chosen_time, state = best[key]
        count, used, seconds = last[key]
        if save_epochs and key == f"{EPOCHS}epochs":
            torch.save(state, folder / f"{stem}.pt")
        model.load_state_dict(state)
        with torch.no_grad():
            scores = model(tx)
            torch.testing.assert_close(scores, forward(model, tx))
            hits = int((scores.argmax(1) == tt).sum().item())
            test_loss = F.cross_entropy(scores, tt).item()
        results.append(dict(size=len(x), seed=seed, mode=mode, position=position, budget=key,
                            steps=count, samples_seen=used, elapsed=seconds, best_step=chosen,
                            best_time=chosen_time, val_loss=val, hits=hits, total=len(tt),
                            accuracy_pct=100*hits/len(tt), test_loss=test_loss))
    return results


def main():
    parser = argparse.ArgumentParser(description="固定秒数和轮数的配对实验")
    parser.add_argument("--matched", action="store_true", help="使用带固定缩放和偏移的同参数量网络作为对照")
    args = parser.parse_args()
    modes_pair = ("affine" if args.matched else "plain", "dynamic")
    prefix = "matched" if args.matched else "time"
    if not torch.cuda.is_available():
        raise RuntimeError("本实验需使用支持 CUDA 的项目虚拟环境。")
    folder = ROOT / "results" / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True)
    meta = dict(modes=modes_pair, gpu=torch.cuda.get_device_name(), pytorch=torch.__version__, cuda=torch.version.cuda,
                config=CONFIG, lr=LR, batch=BATCH, seconds=SECONDS, epochs=EPOCHS,
                check=CHECK, seeds=SEEDS, split_seed=SPLIT_SEED, sizes=SIZES)
    (folder / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(folder, meta, flush=True)
    data = {}
    for n in SIZES:
        data[n] = [(torch.tensor(x, device="cuda"), torch.tensor(y, device="cuda"))
                   for x, y in load_splits("letters", n)]
        for mode in modes_pair:
            warm_up(data[n], mode)
    # 检查所有种子起点一致。数据在计时前统一放到显存。
    for seed in SEEDS:
        p, d = [make_model(seed, mode) for mode in modes_pair]
        if args.matched:
            assert sum(a.numel() for a in p.parameters()) == sum(b.numel() for b in d.parameters())
        for a, b in zip(p.layers.parameters(), d.layers.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        with torch.no_grad():
            inp = data[SIZES[0]][0][0]
            torch.testing.assert_close(forward(p, inp), forward(d, inp), rtol=0, atol=0)
    with (folder / "runs.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = None
        # 轮换不同规模的运行顺序，同一数据量下两种模型各有一半机会先跑。
        for i, seed in enumerate(SEEDS):
            for n in SIZES[i % len(SIZES):] + SIZES[:i % len(SIZES)]:
                modes = modes_pair if (i + SIZES.index(n)) % 2 == 0 else modes_pair[::-1]
                for position, mode in enumerate(modes, 1):
                    rows = run(data[n], seed, mode, position, folder)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=rows[0])
                        writer.writeheader()
                    writer.writerows(rows)
                    f.flush()
                    print(n, seed, mode, [(r["budget"], r["steps"], round(r["accuracy_pct"], 2)) for r in rows], flush=True)


if __name__ == "__main__":
    main()
