"""普通版、零参数 X 和零参数 Z 的 Transformer 配对训练。"""
import json
from datetime import datetime

import torch

import compare_sequence as seq
import converge as cv
from budget_model import weight_bytes
from dual_neuron import build_neuron

ARCH = "transformer"
VARIANTS = ("plain", "x", "z")


@torch.no_grad()
def check_start(tokens):
    for seed in seq.SEEDS:
        plain = build_neuron(ARCH, "plain", seq.CONFIG, seed)
        for v in ("x", "z", "unit"):
            other = build_neuron(ARCH, v, seq.CONFIG, seed)
            assert weight_bytes(other) == weight_bytes(plain)
            for (key, p), (label, q) in zip(plain.named_parameters(), other.named_parameters(), strict=True):
                assert key == label and torch.equal(p, q)
        torch.testing.assert_close(plain.cuda()(tokens), other.cuda()(tokens), rtol=1e-5, atol=1e-5)
    return weight_bytes(plain)


def main():
    data, _, _ = seq.corpus("cuda")
    size = check_start(data[0][:seq.BATCH, :-1])
    folder = seq.ROOT / "results" / f"neurons_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True)
    meta = dict(config=seq.CONFIG, seeds=seq.SEEDS, batch=seq.BATCH, rates=cv.RATES, patience=cv.PATIENCE,
                step_pp=cv.ACC_STEP, step_loss=cv.LOSS_STEP, limit=cv.LIMIT, windows=[len(t) for t in data],
                variants=VARIANTS, archs=[ARCH], bytes={ARCH:size}, gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, cuda=torch.version.cuda, sha256=seq.DIGEST, source=seq.SOURCE,
                x="mean(2*sigmoid(x), dim=-1)", z="2*sigmoid(z)")
    (folder/"config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(folder, meta, flush=True)
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        for i, seed in enumerate(seq.SEEDS):
            order = VARIANTS[i%3:]+VARIANTS[:i%3]
            if i==3:
                order = order[::-1]
            for v in order:
                cv.fit(folder, ARCH, v, seed, data[0], data[1], factory=build_neuron)


if __name__ == "__main__":
    main()
