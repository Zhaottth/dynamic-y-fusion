"""使用方法：双击 run.cmd，或在项目终端输入 python train.py --dataset letters --size 2000 --epochs 20。
先读 model.py 的双权重公式，再按下方 1～4 的顺序阅读。可调参数集中在 options()。
"""
import argparse
import csv
from copy import deepcopy
from datetime import datetime

import torch
from torch import nn

from datasets_local import BATCH, NAMES, ROOT, SPLIT_SEED, load_splits
from model import DualMLP
from prepare_letters import SIZES


def options():
    """1. 设置训练参数。可以改 default，也可以通过命令行只临时修改一次。"""
    parser = argparse.ArgumentParser(description="用双权重网络做多分类")
    parser.add_argument("--dataset", choices=NAMES, default="letters", help="默认使用英文字母识别")
    parser.add_argument("--size", type=int, choices=SIZES, help="字母训练条数，默认用全部 14000 条")
    parser.add_argument("--mode", default="dynamic",
                        choices=["dynamic", "shared", "split", "static", "carry", "plain", "compare"],
                        help="dynamic A 逐个乘，shared B 整层乘，split C 分组乘除，static 独立双参数，"
                             "carry 跨层，plain 普通，compare 普通与 A 对比")
    parser.add_argument("--epochs", type=int, default=20, help="完整看几遍训练集，先试 20，长训练可改 100")
    parser.add_argument("--batch", type=int, help="每步看几条数据，默认按数据规模选择，显存不足时减半")
    parser.add_argument("--lr", type=float, default=0.001, help="Adam 学习率，损失波动大时试 0.0003")
    parser.add_argument("--width", type=int, default=64, help="每个隐藏层的神经元数，可试 32、64、128")
    parser.add_argument("--depth", type=int, default=2, help="隐藏层数，建议 1～4，观察跨层传递用 2 层以上")
    parser.add_argument("--activation", choices=["relu", "gelu", "silu", "tanh"], default="relu", help="主分支的激活函数 f")
    parser.add_argument("--seed", type=int, default=42, help="控制初始权重和样本顺序。数据划分另用固定种子")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="默认有显卡就使用 CUDA")
    parser.add_argument("--menu", action="store_true", help="用中文菜单选择数据和模型")
    args = parser.parse_args()
    if args.menu:
        print("\n选择训练集（直接回车选 4）")
        keys = list(NAMES)
        counts = ["150", "569", "1,797", "20,000（去重后 18,668）", "60,000", "581,012"]
        for number, (key, count) in enumerate(zip(keys, counts), 1):
            print(f"  {number}. {NAMES[key]}  {count} 条")
        choice = input("数据集编号  ").strip() or "4"
        if choice == "4":
            print("四档训练量", " / ".join(map(str, SIZES)))
            size = input("训练条数（回车使用 14000）  ").strip() or str(SIZES[-1])
            if size not in map(str, SIZES):
                parser.error("请直接输入上面列出的训练条数。")
            args.size = int(size)
        modes = {"1": "dynamic", "2": "static", "3": "carry", "4": "plain", "5": "compare",
                 "6": "shared", "7": "split"}
        print("\n1. A 逐神经元乘   2. 独立双参数   3. 继承上一层 Y   4. 普通网络   5. 普通与 A 对比")
        print("6. B 整层共用一个 Y   7. C 每个神经元分组乘除")
        mode = input("模型编号（默认 1）  ").strip() or "1"
        epochs = input("训练轮数（默认 20）  ").strip() or "20"
        if choice not in map(str, range(1, len(keys) + 1)) or mode not in modes or not epochs.isdecimal():
            parser.error("请输入菜单中给出的编号，轮数请用正整数。")
        args.dataset, args.mode, args.epochs = keys[int(choice) - 1], modes[mode], int(epochs)
    if args.size is not None and args.dataset != "letters":
        parser.error("--size 只用于字母数据集。")
    if args.dataset == "letters" and args.size is None:
        args.size = SIZES[-1]
    if args.batch is None:
        args.batch = BATCH[args.dataset]
    if min(args.batch, args.depth, args.width, args.epochs) < 1 or not 0 < args.lr < float("inf"):
        parser.error("轮数、批量、宽度、层数和学习率都必须大于 0。")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("当前解释器不能使用 CUDA，可改用 --device cpu。")
    return args


@torch.no_grad()  # 评估只读参数，不需要建立用于求导的计算图。
def evaluate(model, data, loss_fn):
    features, target = data
    model.eval()
    scores = model(features)
    loss = loss_fn(scores, target).item()
    # 每行最高分对应的类别就是预测结果；用命中数除以样本总数。
    accuracy = (scores.argmax(dim=1) == target).float().mean().item()
    return loss, accuracy


def train_one(args, mode, splits, folder):
    """2. 初始化网络。对照实验使用完全相同的基础权重、数据划分和每轮样本顺序。"""
    (features, target), validation, test = splits
    torch.manual_seed(args.seed)
    order = torch.Generator(device=args.device).manual_seed(args.seed)
    config = dict(inputs=features.shape[1], classes=int(target.max().item()) + 1,
                  width=args.width, depth=args.depth, mode=mode, activation=args.activation)
    model = DualMLP(**config).to(args.device)
    loss_fn = nn.CrossEntropyLoss()  # 多分类交叉熵。target 是答案，和公式中的 y 分开命名。
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"\n模型 {mode}，可训练参数 {sum(p.numel() for p in model.parameters()):,} 个")
    best_loss = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        # 3. 每轮打乱训练集。把索引切成小批次，最后一批不足 batch 条也会使用。
        model.train()
        total_loss = torch.zeros((), device=args.device)
        indices = torch.randperm(len(target), device=args.device, generator=order)
        for rows in indices.split(args.batch):
            x_batch, t_batch = features[rows], target[rows]
            optimizer.zero_grad(set_to_none=True)  # 清掉上一步的梯度，避免错误累加。
            scores = model(x_batch)                # 前向传播，算出每个类别的分数。
            loss = loss_fn(scores, t_batch)        # 对比真实类别，得到这一批的平均损失。
            loss.backward()                        # 反向传播，计算 W、b 和调节参数的梯度。
            optimizer.step()                       # 每一批就更新一次参数，无须等一整轮。
            total_loss += loss.detach() * len(rows)  # 先还原成总和，避免高估最后一个小批次。
        train_loss = total_loss.item() / len(target)
        val_loss, val_acc = evaluate(model, validation, loss_fn)
        history.append([epoch, train_loss, val_loss, val_acc])
        print(f"第 {epoch:3}/{args.epochs} 轮  训练损失 {train_loss:.4f}  验证损失 {val_loss:.4f}  验证准确率 {val_acc:.2%}")
        if val_loss < best_loss:
            # 深拷贝保存当前最优参数，防止后续轮次修改同一份张量。
            best_loss, best_epoch, best_state = val_loss, epoch, deepcopy(model.state_dict())

    # 4. 只按验证损失选轮次，选完之后用保留的测试集测一次。
    if best_loss == float("inf"):
        raise RuntimeError("没有得到有效的验证损失，请降低学习率后重试。")
    model.load_state_dict(best_state)
    test_loss, test_acc = evaluate(model, test, loss_fn)
    print(f"选中第 {best_epoch} 轮，测试损失 {test_loss:.4f}，测试准确率 {test_acc:.2%}")
    with torch.no_grad():
        if model.gains:
            model(features[:1], show_y=True)  # 用同一个训练样本观察两层的 y。
        if mode == "static":
            print("第一个神经元学到的前 6 个独立 y", model.layers[0].y[0, :6].tolist())
    # 每次运行放在单独的目录，重新训练不会覆盖上次结果。
    with (folder / f"{mode}.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["轮次", "训练交叉熵", "验证交叉熵", "验证准确率（0～1）"])
        writer.writerows(history)
    torch.save(dict(config=config, weights=best_state, options=vars(args), split_seed=SPLIT_SEED,
                    best_epoch=best_epoch, test_loss=test_loss, test_accuracy=test_acc),
               folder / f"{mode}.pt")
    return test_acc


def main():
    args = options()
    device_name = torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU"
    print(f"设备 {device_name}，数据集 {NAMES[args.dataset]}，每批 {args.batch} 条")
    # 这些数据能放入本机显存，一次传完，避免每一步都从内存复制到显卡。
    splits = [(torch.as_tensor(x, dtype=torch.float32, device=args.device),
               torch.as_tensor(target, dtype=torch.long, device=args.device))
              for x, target in load_splits(args.dataset, args.size)]
    print("训练 / 验证 / 测试样本数", [len(target) for _, target in splits])
    tag = f"letters_{args.size}" if args.dataset == "letters" else args.dataset
    folder = ROOT / "results" / f"{tag}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True)
    if args.mode == "compare":
        base = train_one(args, "plain", splits, folder)
        dual = train_one(args, "dynamic", splits, folder)
        print(f"本次动态版与普通版测试准确率差 {(dual-base)*100:+.2f} 个百分点。单次结果不能证明稳定优势。")
    else:
        train_one(args, args.mode, splits, folder)
    print("权重和每轮记录已保存到", folder)


if __name__ == "__main__":
    main()
