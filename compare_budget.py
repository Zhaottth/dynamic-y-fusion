"""普通、完整 C 和等大小 C。对比固定批量与按实测显存选择批量的结果。"""
import csv
import gc
import json
import math
import time
from datetime import datetime

import torch

import compare_sequence as seq
from budget_model import build, export, restore, weight_bytes

MIB = 2**20
CAP = 192 * MIB
BATCH = 64
SECONDS = 5
EPOCHS = 3
VARIANTS = ("plain", "split", "compact")
CASES = ("plain", "split", "compact", "split_matched", "compact_matched")


def clean():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def prepare():
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(CAP/total)
    return seq.corpus("cuda")[0]


def probe(arch, variant, batch, train):
    net = build(arch, variant, seq.CONFIG, 0).cuda()
    opt = seq.optimizer(net)
    order = torch.arange(len(train), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    for rows in order[:batch*4].split(batch):
        seq.step(net, opt, train[rows])
    if len(train) % batch:
        seq.step(net, opt, train[order[-(len(train) % batch):]])
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated()


def calibrate(arch, train, log):
    batches = {v: BATCH for v in VARIANTS}
    for v in VARIANTS:
        clean()
        peaks = {}
        def sample(b):
            if b not in peaks:
                peaks[b] = probe(arch, v, b, train)
                log.append(dict(arch=arch, variant=v, batch=b, peak=peaks[b]))
            return peaks[b]
        sample(BATCH)
        if v == "plain":
            target = peaks[BATCH]
        else:
            lo, hi = 8, BATCH
            while lo <= hi:
                mid = (lo+hi)//2
                if sample(mid) < target:
                    lo = mid+1
                else:
                    hi = mid-1
            best = min(peaks, key=lambda b: abs(peaks[b]-target))
            for b in range(max(8,best-3), min(BATCH,best+3)+1):
                sample(b)
            best = max((b for b in peaks if peaks[b] <= target), key=lambda b: peaks[b])
            batches[v+"_matched"] = best
        print(arch, v, {b:round(n/MIB,2) for b,n in peaks.items()}, flush=True)
    return batches


def snapshot(net):
    return {key: tensor.detach().cpu() for key, tensor in net.state_dict().items()}


def train_one(arch, case, batch, seed, train):
    variant = case.split("_")[0]
    clean()
    net = build(arch, variant, seq.CONFIG, seed).cuda()
    opt = seq.optimizer(net)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    steps = seen = 0
    fixed = EPOCHS*math.ceil(len(train)/batch)
    saved = {}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    elapsed = 0.
    while elapsed < SECONDS:
        indices = torch.randperm(len(train), generator=gen, device="cuda")
        for rows in indices.split(batch):
            seq.step(net, opt, train[rows])
            steps += 1
            seen += len(rows)*seq.CONFIG["length"]
            if steps % 10 and steps != fixed and elapsed < SECONDS-0.12:
                continue
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            if elapsed > SECONDS:
                break
            # 最后 0.12 秒逐步保存，超时更新不会进入成绩。定轮次结果也不按测试集挑选。
            if steps == fixed or elapsed >= SECONDS-0.12:
                state = snapshot(net)
                point = (state, elapsed, seen, steps, torch.cuda.max_memory_allocated(),
                         torch.cuda.max_memory_reserved())
                if steps == fixed:
                    saved["3epochs"] = point
                if elapsed >= SECONDS-0.12:
                    saved["5s"] = point
        del indices, rows
    if "5s" not in saved or "3epochs" not in saved:
        raise RuntimeError(f"{arch} {case} 未在预算内到达检查点，耗时 {elapsed:.3f}，共 {steps} 步")
    return saved


@torch.no_grad()
def evaluate_saved(arch, case, batch, seed, pos, points, data, folder):
    variant = case.split("_")[0]
    clean()
    rows = []
    net = build(arch, variant, seq.CONFIG, seed)
    for key, (state, seconds, tokens, steps, peak, reserved) in points.items():
        net.load_state_dict(state)
        path = folder / f"{arch}_{case}_{seed}_{key}.f32"
        export(net, path)
        stored = restore(build(arch, variant, seq.CONFIG, 0), path)
        for a, b in zip(net.parameters(), stored.parameters()):
            assert torch.equal(a, b)
        stored.cuda()
        loss, hits = seq.evaluate(stored, data[-1], True)
        total = len(data[-1])*seq.CONFIG["length"]
        assert reserved <= CAP and math.isfinite(loss)
        rows.append(dict(arch=arch, case=case, variant=variant, seed=seed, position=pos, budget=key,
                         batch=batch, steps=steps, tokens=tokens, seconds=seconds, peak=peak,
                         reserved=reserved, weight_bytes=weight_bytes(net), hits=hits, total=total,
                         accuracy=100*hits/total, loss=loss, ppl=math.exp(loss), file=path.name))
        del stored
    return rows


def main():
    data = prepare()
    folder = seq.ROOT / "results" / f"budget_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True)
    print(folder, flush=True)
    log = []
    batches = {a: calibrate(a, data[0], log) for a in seq.ARCHS}
    seq.write_csv(folder / "calibration.csv", log)
    meta = dict(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, torch=torch.__version__,
                config=seq.CONFIG, sha256=seq.DIGEST, source=seq.SOURCE, seconds=SECONDS,
                epochs=EPOCHS, cap_bytes=CAP, seeds=seq.SEEDS, batches=batches, lr=seq.LR,
                windows=[len(x) for x in data], cases=CASES)
    (folder / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(batches, flush=True)
    with (folder / "runs.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = None
        for i, seed in enumerate(seq.SEEDS):
            for j in range(len(seq.ARCHS)):
                arch = seq.ARCHS[(i+j)%3]
                # 每个模式在四个种子内平均处于第 3 位，尽量抵消先后顺序影响。
                k = (i//2+2*seq.ARCHS.index(arch))%len(CASES)
                order = CASES[k:]+CASES[:k]
                if i%2:
                    order = order[::-1]
                for pos, case in enumerate(order, 1):
                    batch = batches[arch][case]
                    points = train_one(arch, case, batch, seed, data[0])
                    rows = evaluate_saved(arch, case, batch, seed, pos, points, data, folder)
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=rows[0])
                        writer.writeheader()
                    writer.writerows(rows)
                    out.flush()
                    print(arch, case, seed, batch, [(r["budget"], round(r["seconds"], 4),
                          round(r["peak"]/MIB, 2), round(r["accuracy"], 3)) for r in rows], flush=True)


if __name__ == "__main__":
    main()
