"""普通网络与 A/B/C 同机配对。计时、选模规则沿用 compare_time.py。"""
import csv
import json
from datetime import datetime

import torch

import compare_time as bench
from datasets_local import ROOT, SPLIT_SEED, load_splits
from model import MIN_GAIN
from prepare_letters import SIZES

MODES = ("plain", "dynamic", "shared", "split")


def order_for(index):
    # 每个模型四次各占一个位置，任意两种模型前后相邻的次数也相等。
    return [MODES[(index + offset) % 4] for offset in (0, 1, 3, 2)]


@torch.no_grad()
def check_start(x):
    for seed in bench.SEEDS:
        plain = bench.make_model(seed, "plain")
        for mode in MODES[1:]:
            net = bench.make_model(seed, mode)
            for p, q in zip(plain.layers.parameters(), net.layers.parameters()):
                torch.testing.assert_close(p, q, rtol=0, atol=0)
            torch.testing.assert_close(plain(x), net(x))
            torch.testing.assert_close(bench.forward(net, x), net(x))


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("对照计时需要 CUDA。单独训练可运行 train.py --device cpu。")
    folder = ROOT / "results" / f"abc_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True)
    meta = dict(modes=MODES, gpu=torch.cuda.get_device_name(), pytorch=torch.__version__,
                cuda=torch.version.cuda, config=bench.CONFIG, lr=bench.LR, batch=bench.BATCH,
                seconds=bench.SECONDS, epochs=bench.EPOCHS, check=bench.CHECK, seeds=bench.SEEDS,
                split_seed=SPLIT_SEED, sizes=SIZES, min_gain_C=MIN_GAIN,
                parameters={m: sum(p.numel() for p in bench.make_model(0, m).parameters()) for m in MODES})
    (folder / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(folder, meta, flush=True)
    writer = None
    with (folder / "runs.csv").open("w", newline="", encoding="utf-8-sig") as f:
        for j, size in enumerate(reversed(SIZES)):
            data = [(torch.as_tensor(x, device="cuda"), torch.as_tensor(t, device="cuda"))
                    for x, t in load_splits("letters", size)]
            check_start(data[0][0][:bench.BATCH])
            for mode in MODES:
                bench.warm_up(data, mode)
            for i, seed in enumerate(bench.SEEDS):
                for pos, mode in enumerate(order_for(i+j), 1):
                    rows = bench.run(data, seed, mode, pos, folder, save_epochs=size == max(SIZES))
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=rows[0])
                        writer.writeheader()
                    writer.writerows(rows)
                    f.flush()
                    print(size, seed, mode, [(r["budget"], round(r["accuracy_pct"], 2), r["steps"],
                                             round(r["elapsed"], 3)) for r in rows[-2:]], flush=True)
    print("训练完成", folder)


if __name__ == "__main__":
    main()
