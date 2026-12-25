"""普通版、保留旧 Z 的固定 Y 对照和三种无参数 Y。"""
import json
from datetime import datetime

import torch

import compare_sequence as seq
import converge as cv
from budget_model import weight_bytes
from state_neuron import EPS, RULES, build_state

ARCH = "transformer"
VARIANTS = ("plain", *RULES)


def check_start():
    for seed in seq.SEEDS:
        plain = build_state(ARCH, "plain", seq.CONFIG, seed)
        for variant in RULES:
            other = build_state(ARCH, variant, seq.CONFIG, seed)
            assert weight_bytes(other) == weight_bytes(plain)
            for (key,p),(name,q) in zip(plain.named_parameters(),other.named_parameters(),strict=True):
                assert name == key and torch.equal(p,q)
    return weight_bytes(plain)


def main():
    size = check_start()
    data, _, _ = seq.corpus("cuda")
    folder = seq.ROOT / "results" / f"state_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True)
    meta = dict(config=seq.CONFIG, seeds=seq.SEEDS, batch=seq.BATCH, rates=cv.RATES, patience=cv.PATIENCE,
                step_pp=cv.ACC_STEP, step_loss=cv.LOSS_STEP, limit=cv.LIMIT, windows=[len(t) for t in data],
                variants=VARIANTS, archs=[ARCH], bytes={ARCH:size}, gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, cuda=torch.version.cuda, sha256=seq.DIGEST, source=seq.SOURCE,
                epsilon=EPS, primary="acc", control="unit", lr=seq.LR)
    (folder/"config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(folder, meta, flush=True)
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        for i, seed in enumerate(seq.SEEDS):
            offset = 2*(i//2)
            order = VARIANTS[offset:] + VARIANTS[:offset]
            for v in (order if i%2==0 else order[::-1]):
                cv.fit(folder, ARCH, v, seed, data[0], data[1], factory=build_state)


if __name__ == "__main__":
    main()
