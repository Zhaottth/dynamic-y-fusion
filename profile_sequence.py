"""加载 48 个等轮次检查点。复核命中数，单独测量 64 字符输入的完整前向。"""
import csv
import sys
import time
from pathlib import Path

import torch

from compare_sequence import BUDGETS, MODES, ROOT, ARCHS, SEEDS, corpus, evaluate, make, write_csv

CALLS = 100


@torch.inference_mode()
def measure(net, x):
    for _ in range(20):
        net(x)
    torch.cuda.synchronize()
    initial = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    net(x)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - initial
    start = time.perf_counter()
    for _ in range(CALLS):
        net(x)
    torch.cuda.synchronize()
    return (time.perf_counter()-start)*1e6/CALLS, peak


def main(folder):
    with (folder / "runs.csv").open(encoding="utf-8-sig") as f:
        records = [r for r in csv.DictReader(f) if r["budget"] == BUDGETS[0]]
    assert len(records) == len(ARCHS)*len(MODES)*len(SEEDS)
    test = corpus("cuda")[0][-1]
    rows = []
    for r in records:
        arch, mode, seed = r["arch"], r["mode"], int(r["seed"])
        net = make(arch, mode, seed)
        state = torch.load(folder / f"{arch}_{mode}_{seed}.pt", map_location="cuda", weights_only=True)
        net.load_state_dict(state)
        del state
        net.eval()
        loss, hits = evaluate(net, test, True)
        assert hits == int(r["hits"]) and abs(loss-float(r["loss"])) < 1e-5
        for batch in (1, 64):
            x = test[:batch, :-1].contiguous()
            us, peak = measure(net, x)
            rows.append(dict(arch=arch, mode=mode, seed=seed, batch=batch, calls=CALLS,
                             us_per_batch=us, forward_extra_bytes=peak, checked_hits=hits))
        print(arch, mode, seed, "复核通过", flush=True)
    write_csv(folder / "inference.csv", rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else max((ROOT / "results").glob("sequence_*")))
