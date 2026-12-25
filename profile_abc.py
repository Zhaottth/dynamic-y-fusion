"""在训练完成后单独测量推理和显存。传入 results/abc_... 或默认使用最新目录。"""
import csv
import gc
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn

import compare_time as bench
from compare_abc import MODES, order_for
from datasets_local import ROOT, load_splits
from model import DualLinear, Gain, MIN_GAIN, SharedGain

WIDTH = 4096
REPEATS = 2  # 每个种子两轮，四个种子合计八轮
CALLS = 300


class Projection(nn.Module):
    """模拟前层给出 z 之后的激活、增益和一次投影。没有注意力、缓存或解码循环。"""
    def __init__(self, mode):
        super().__init__()
        self.layer = DualLinear(WIDTH, WIDTH, split=mode == "split")
        self.gate = None
        if mode != "plain":
            self.gate = SharedGain(WIDTH) if mode == "shared" else Gain(WIDTH)
            with torch.no_grad():
                self.gate.a.normal_(std=0.1 / WIDTH**0.5 if mode == "shared" else 0.1)

    def forward(self, z):
        x = torch.relu(z)
        return self.layer(x, self.gate(z, 1.) if self.gate is not None else None)


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def load_model(folder, seed, mode, size):
    net = bench.make_model(seed, mode)
    net.load_state_dict(torch.load(folder / f"{size}_{seed}_{mode}.pt", map_location="cuda",
                                   weights_only=True))
    return net.eval()


def train_memory(mode, inputs, labels):
    # 排除常驻数据、CUDA 上下文和缓存池。包括模型、已预热的 Adam、梯度及单步工作张量。
    gc.collect()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    model = bench.make_model(0, mode)
    opt = torch.optim.Adam(model.parameters(), lr=bench.LR)
    rows = torch.arange(bench.BATCH, device="cuda")
    for _ in range(5):
        bench.update(model, opt, inputs, labels, rows)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    bench.update(model, opt, inputs, labels, rows)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - before


@torch.inference_mode()
def measure(net, x):
    # 输出不传回 CPU。预热后单独读一次峰值，再测连续调用的均摊时间。
    for _ in range(60):
        net(x)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = net(x)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    assert torch.isfinite(result).all().item()
    del result
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(CALLS):
        net(x)
    torch.cuda.synchronize()
    return (time.perf_counter()-start)*1e6/CALLS, peak


@torch.inference_mode()
def check_checkpoint(net, x, t, record):
    hits = (net(x).argmax(1) == t).sum().item()
    assert hits == int(record["hits"])
    if net.mode == "split":
        for i, gain in enumerate(net.gains):
            z = net.layers[i](x, y if i else None)
            y = gain(z, 1.)
            x = net.f(z)
            yield dict(seed=record["seed"], layer=i+1, total=y.numel(),
                       clipped=int((y < MIN_GAIN).sum()), min_y=y.min().item(), max_y=y.max().item())


@torch.inference_mode()
def check_shared(folder):
    """相同 B 权重的两种点积写法。单独复测，以免把实现成本当作结构的固定开销。"""
    size = max(json.loads((folder / "config.json").read_text(encoding="utf-8"))["sizes"])
    x = torch.as_tensor(load_splits("letters", size)[-1][0], device="cuda")
    rows = []
    for i, seed in enumerate(bench.SEEDS):
        net = load_model(folder, seed, "shared", size)
        ref = net(x)
        for gate in net.gains:
            gate.use_sum = True
        alt = net(x)
        changes = (alt.argmax(-1) != ref.argmax(-1)).sum().item()
        error = (alt-ref).abs().max().item()
        for batch in (1, 128):
            for use_sum in (bool(i%2), not bool(i%2)):
                for gate in net.gains:
                    gate.use_sum = use_sum
                us, peak = measure(net, x[:batch])
                rows.append(dict(seed=seed, batch=batch, method="sum" if use_sum else "linear",
                                 forward_extra_bytes=peak, us_per_batch=us, changed_labels=changes,
                                 test_examples=len(x), max_logit_diff=error))
    write_table(folder / "shared_memory.csv", rows)


def main(folder):
    meta = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    size = max(meta["sizes"])
    with (folder / "runs.csv").open(encoding="utf-8-sig") as f:
        records = {(int(r["seed"]), r["mode"]): r for r in csv.DictReader(f)
                   if int(r["size"]) == size and r["budget"] == f"{bench.EPOCHS}epochs"}
    train, _, test = load_splits("letters", size)
    x, t = [torch.as_tensor(a, device="cuda") for a in test]
    inputs, labels = [torch.as_tensor(a, device="cuda") for a in train]
    clips = []
    for (seed, mode), record in records.items():
        clips.extend(check_checkpoint(load_model(folder, seed, mode, size), x, t, record))
    assert len(records) == len(bench.SEEDS)*len(MODES)
    write_table(folder / "clipping.csv", clips)
    memory = {m: train_memory(m, inputs, labels) for m in MODES}
    rows, summary = [], []
    for case in ("letters_fp32", "projection4096_bf16"):
        small = case == "letters_fp32"
        for batch in (1, 128):
            group = []
            for index, seed in enumerate(bench.SEEDS):
                torch.manual_seed(seed)
                data = x[:batch] if small else torch.randn(batch, WIDTH, device="cuda", dtype=torch.bfloat16)
                nets = {}
                for m in MODES:
                    torch.manual_seed(seed)
                    nets[m] = (load_model(folder, seed, m, size) if small else
                               Projection(m).to(device="cuda", dtype=data.dtype).eval())
                for j in range(REPEATS):
                    for mode in order_for(index + 2*j):
                        net = nets[mode]
                        us, peak = measure(net, data)
                        params = sum(p.numel()*p.element_size() for p in net.parameters())
                        group.append(dict(case=case, batch=batch, mode=mode, seed=seed, repeat=j+1,
                                          calls=CALLS, us_per_batch=us, parameter_bytes=params,
                                          forward_extra_bytes=peak))
                del net, nets
            rows.extend(group)
            for mode in MODES:
                values = [r for r in group if r["mode"] == mode]
                times = [r["us_per_batch"] for r in values]
                q1, _, q3 = statistics.quantiles(times, n=4, method="inclusive")
                summary.append(dict(case=case, batch=batch, mode=mode, median_us=statistics.median(times),
                                    q1_us=q1, q3_us=q3, parameter_bytes=values[0]["parameter_bytes"],
                                    forward_extra_bytes=max(r["forward_extra_bytes"] for r in values),
                                    train_step_peak_bytes=memory[mode] if small and batch == bench.BATCH else ""))
                print(summary[-1], flush=True)
    write_table(folder / "inference_runs.csv", rows)
    write_table(folder / "inference.csv", summary)
    check_shared(folder)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else max((ROOT / "results").glob("abc_*")))
