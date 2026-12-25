"""同大小普通版和 C 的独立收敛实验。只用训练集更新、验证集调度和选模。"""
import csv
import json
import math
import time
from datetime import datetime

import torch

import compare_sequence as seq
from budget_model import build, export, weight_bytes

VARIANTS = ("plain", "compact")
RATES = (seq.LR, seq.LR/4, seq.LR/16)
PATIENCE = (4, 4, 6)
ACC_STEP = 0.05   # 百分点
LOSS_STEP = 0.002
LIMIT = 150


class Plateau:
    """保留真实最佳值；阈值仅用于判断是否仍有明显改善。"""
    def __init__(self):
        self.stage = self.stale = 0
        self.acc_ref = -math.inf
        self.loss_ref = math.inf

    def update(self, acc, loss):
        improved = False
        if acc >= self.acc_ref + ACC_STEP:
            self.acc_ref = acc
            improved = True
        if loss <= self.loss_ref - LOSS_STEP:
            self.loss_ref = loss
            improved = True
        self.stale = 0 if improved else self.stale + 1
        if self.stale < PATIENCE[self.stage]:
            return "continue"
        if self.stage == len(RATES)-1:
            return "stop"
        self.stage += 1
        self.stale = 0
        return "reduce"


class TrainStep:
    """在非默认 CUDA 流中先正常训练 4 步，再捕获固定形状的一步。尾批仍按实际条数训练。"""
    def __init__(self, net):
        self.net = net
        self.rate = torch.tensor(RATES[0], device="cuda")
        self.opt = torch.optim.AdamW(net.parameters(), lr=self.rate, weight_decay=0.01,
                                     fused=True, capturable=True)
        self.graph = None
        self.count = 0

    def __call__(self, batch):
        self.count += 1
        if self.count <= 4 or len(batch) != seq.BATCH:
            seq.step(self.net, self.opt, batch)
            return
        if self.graph is None:
            self.inputs = torch.empty_like(batch)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                seq.step(self.net, self.opt, self.inputs)
        self.inputs.copy_(batch)
        self.graph.replay()

    def tensors(self):
        for param in self.net.parameters():
            yield param
            state = self.opt.state[param]
            for key in ("step", "exp_avg", "exp_avg_sq"):
                yield state[key]

    @torch.no_grad()
    def save(self):
        self.saved = [x.clone() for x in self.tensors()]

    @torch.no_grad()
    def restart(self, rate):
        # CUDA 图引用固定地址，原地恢复权重和 AdamW 动量。
        for x, best in zip(self.tensors(), self.saved, strict=True):
            x.copy_(best)
        self.rate.fill_(rate)


def fit(folder, arch, variant, seed, train, valid, *, factory=build):
    stem = f"{arch}_{variant}_{seed}"
    net = factory(arch, variant, seq.CONFIG, seed).cuda()
    trainer = TrainStep(net)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    plateau = Plateau()
    best_rank, least_loss = (-math.inf, -math.inf), math.inf
    total = len(valid)*seq.CONFIG["length"]
    torch.cuda.synchronize()
    start = time.perf_counter()
    with (folder / f"{stem}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        for epoch in range(1, LIMIT+1):
            stage = plateau.stage
            net.train()
            order = torch.randperm(len(train), device="cuda", generator=gen)
            for rows in order.split(seq.BATCH):
                trainer(train[rows])
            val_loss, hits = seq.evaluate(net, valid, True)
            train_loss, _ = seq.evaluate(net, train[:512])
            val_acc = 100*hits/total
            if not math.isfinite(val_loss+train_loss):
                raise RuntimeError(f"{stem} 第 {epoch} 轮出现无效损失")
            if (hits, -val_loss) > best_rank:
                best_rank, best_epoch = (hits, -val_loss), epoch
                trainer.save()
                export(net, folder / f"{stem}_acc.f32")
            if val_loss < least_loss:
                least_loss, loss_epoch = val_loss, epoch
                export(net, folder / f"{stem}_loss.f32")
            action = plateau.update(val_acc, val_loss)
            if action == "reduce":
                trainer.restart(RATES[plateau.stage])
            record = dict(epoch=epoch, lr=RATES[stage], train_sample_loss=train_loss,
                          val_loss=val_loss, val_hits=hits, val_accuracy=val_acc,
                          best_acc_epoch=best_epoch, best_loss_epoch=loss_epoch, action=action,
                          elapsed=time.perf_counter()-start)
            if epoch == 1:
                writer = csv.DictWriter(f, fieldnames=record)
                writer.writeheader()
            writer.writerow(record)
            f.flush()
            if action == "stop":
                break
    if action != "stop":
        raise RuntimeError(f"{stem} 触及 {LIMIT} 轮保护上限，未满足停止条件")
    print(stem, "停止轮次", epoch, "最佳准确率轮次", best_epoch, "验证准确率",
          round(100*best_rank[0]/total,3), "最低损失轮次", loss_epoch, "耗时", round(record["elapsed"],1),
          flush=True)


def main():
    folder = seq.ROOT / "results" / f"converge_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True)
    data, _, _ = seq.corpus("cuda")
    counts = {}
    for arch in seq.ARCHS:
        sizes = [weight_bytes(build(arch, v, seq.CONFIG, 0)) for v in VARIANTS]
        assert sizes[0] == sizes[1]
        counts[arch] = sizes[0]
    meta = dict(config=seq.CONFIG, seeds=seq.SEEDS, batch=seq.BATCH, rates=RATES, patience=PATIENCE,
                step_pp=ACC_STEP, step_loss=LOSS_STEP, limit=LIMIT, windows=[len(t) for t in data],
                variants=VARIANTS, archs=seq.ARCHS, bytes=counts, gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, cuda=torch.version.cuda, sha256=seq.DIGEST, source=seq.SOURCE)
    (folder/"config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(folder, meta, flush=True)
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        for i, seed in enumerate(seq.SEEDS):
            for arch in seq.ARCHS[i%3:]+seq.ARCHS[:i%3]:
                for v in (VARIANTS if i%2 == 0 else VARIANTS[::-1]):
                    fit(folder, arch, v, seed, data[0], data[1])


if __name__ == "__main__":
    main()
