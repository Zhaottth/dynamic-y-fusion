"""运行三种架构、四种调节方式的 48 次字符预测实验。"""
import csv
import hashlib
import json
import math
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.nn import functional as F

from sequence_model import ARCHS, MODES, CharModel

ROOT = Path(__file__).resolve().parent
SOURCE = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DIGEST = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
SEEDS = (42, 11, 22, 33)
CONFIG = dict(width=96, heads=4, length=64, vocab=65)
BATCH, EPOCHS, SECONDS, CHECK = 64, 3, 5, 50
LR = 0.002
BUDGETS = (f"{EPOCHS}epochs", f"{SECONDS}s")


def corpus(device="cpu"):
    raw = (ROOT / "data" / "tinyshakespeare.txt").read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("语料校验失败，请按 README 还原 tinyshakespeare.txt")
    text = raw.decode("ascii")
    a, b = int(0.8*len(text)), int(0.9*len(text))
    parts = (text[:a], text[a:b], text[b:])
    vocab = sorted(set(parts[0]))
    assert len(vocab) == CONFIG["vocab"]
    codes = {c: i for i, c in enumerate(vocab)}
    data = []
    for part in parts:
        ids = torch.tensor([codes[c] for c in part], dtype=torch.long, device=device)
        # 相邻窗口仅共享末尾目标和下一窗口首个输入。目标字符位置不重复，窗口不跨分区。
        data.append(ids.unfold(0, CONFIG["length"]+1, CONFIG["length"]).contiguous())
    return data, vocab, [len(p) for p in parts]


def make(arch, mode, seed):
    torch.manual_seed(seed)
    return CharModel(arch, mode, **CONFIG).cuda()


def optimizer(net):
    return torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01, fused=True)


def step(net, opt, batch):
    opt.zero_grad(set_to_none=True)
    scores = net(batch[:, :-1])
    loss = F.cross_entropy(scores.flatten(0, 1), batch[:, 1:].reshape(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
    opt.step()


@torch.no_grad()
def evaluate(net, windows, count_hits=False):
    net.eval()
    loss = torch.zeros((), device=windows.device)
    hits = torch.zeros((), device=windows.device, dtype=torch.long)
    for batch in windows.split(256):
        scores = net(batch[:, :-1]).flatten(0, 1)
        target = batch[:, 1:].reshape(-1)
        loss += F.cross_entropy(scores, target, reduction="sum")
        if count_hits:
            hits += (scores.argmax(-1) == target).sum()
    return loss.item() / (len(windows)*CONFIG["length"]), int(hits.item())


def warm_and_check(arch, data):
    train, val, _ = data
    counts = {}
    for seed in SEEDS:
        plain = make(arch, "plain", seed)
        with torch.no_grad():
            x = train[:BATCH, :-1]
            start = plain(x)
            for m in MODES:
                net = make(arch, m, seed)
                counts[m] = sum(p.numel() for p in net.parameters())
                for k, p in plain.named_parameters():
                    torch.testing.assert_close(p, net.get_parameter(k), rtol=0, atol=0)
                torch.testing.assert_close(net(x), start, atol=1e-5, rtol=1e-5)
    for mode in MODES:
        net = make(arch, mode, 0)
        opt = optimizer(net)
        for chunk in train[:BATCH*20].split(BATCH):
            step(net, opt, chunk)
        evaluate(net, val)
    torch.cuda.synchronize()
    return counts


def run(arch, mode, seed, pos, folder, data):
    train, valid, test = data
    net = make(arch, mode, seed)
    opt = optimizer(net)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    per_epoch = math.ceil(len(train)/BATCH)
    fixed = per_epoch*EPOCHS
    checks, best, last = [], {}, {}
    seen = steps = 0
    elapsed = 0.
    torch.cuda.synchronize()
    start = time.perf_counter()
    while steps < fixed or elapsed < SECONDS:
        order = torch.randperm(len(train), device="cuda", generator=generator)
        for rows in order.split(BATCH):
            net.train()
            step(net, opt, train[rows])
            steps += 1
            seen += len(rows)*CONFIG["length"]
            if (steps % per_epoch) % CHECK:
                continue
            value, _ = evaluate(net, valid)
            if not math.isfinite(value):
                raise RuntimeError("验证损失无效")
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            point = dict(step=steps, seconds=elapsed, tokens=seen, val_loss=value)
            checks.append(point)
            for key, allowed in zip(BUDGETS, (steps <= fixed, elapsed <= SECONDS)):
                if allowed:
                    last[key] = point
                    if key not in best or value < best[key][0]["val_loss"]:
                        best[key] = (point, state)
            if steps >= fixed and elapsed >= SECONDS:
                break
    stem = f"{arch}_{mode}_{seed}"
    write_csv(folder / f"{stem}.csv", checks)
    results = []
    for budget in BUDGETS:
        chosen, weights = best[budget]
        net.load_state_dict(weights)
        loss, hits = evaluate(net, test, True)
        if budget == BUDGETS[0]:
            torch.save(weights, folder / f"{stem}.pt")
        end = last[budget]
        total = len(test)*CONFIG["length"]
        results.append(dict(arch=arch, mode=mode, seed=seed, position=pos, budget=budget,
                            steps=end["step"], seconds=end["seconds"], tokens=end["tokens"],
                            best_step=chosen["step"], best_time=chosen["seconds"], val_loss=chosen["val_loss"],
                            hits=hits, total=total, accuracy=100*hits/total, loss=loss, ppl=math.exp(loss)))
    return results


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("训练计时需要 CUDA")
    data, vocab, sizes = corpus("cuda")
    folder = ROOT / "results" / f"sequence_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True)
    meta = dict(source=SOURCE, sha256=DIGEST, sizes=sizes, windows=[len(t) for t in data],
                vocab=vocab, config=CONFIG, archs=ARCHS, modes=MODES, batch=BATCH, epochs=EPOCHS,
                seconds=SECONDS, check=CHECK, lr=LR, seeds=SEEDS, gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, cuda=torch.version.cuda, parameters={})
    print(folder, meta, flush=True)
    writer = None
    with (folder / "runs.csv").open("w", encoding="utf-8-sig", newline="") as out:
        for arch in ARCHS:
            meta["parameters"][arch] = warm_and_check(arch, data)
        (folder / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        for i, seed in enumerate(SEEDS):
            for j in range(len(ARCHS)):
                arch = ARCHS[(i+j) % len(ARCHS)]
                modes = [MODES[(i+offset) % 4] for offset in (0, 1, 3, 2)]
                for pos, mode in enumerate(modes, 1):
                    rows = run(arch, mode, seed, pos, folder, data)
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=rows[0])
                        writer.writeheader()
                    writer.writerows(rows)
                    out.flush()
                    print(seed, arch, mode, [(r["budget"], round(r["accuracy"], 2), round(r["ppl"], 3),
                                             round(r["seconds"], 2), r["steps"]) for r in rows], flush=True)
    print("训练完成", folder)


if __name__ == "__main__":
    main()
