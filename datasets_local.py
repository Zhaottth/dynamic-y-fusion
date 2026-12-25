"""使用方法：python datasets_local.py 准备本地数据，python datasets_local.py forest 另行下载森林数据。
训练脚本会按需调用这里的函数。只读取课程原文件，不修改；已有项目数据不会被重复覆盖。
"""
import os
from pathlib import Path
from prepare_letters import LETTER_DIR, SIZES, SPLIT_SEED, prepare_letters
import sys

import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent            # 跟随本脚本所在目录，换工作目录也能运行。
DATA = ROOT / "data"                              # 项目自己的数据目录。
COURSE = Path(os.environ.get("CIFAR10_SOURCE", DATA))  # 可指向已有 CIFAR-10 的父目录。
NAMES = {
    "iris": "鸢尾花品种",
    "cells": "乳腺细胞核特征",
    "digits": "手写数字",
    "letters": "英文字母识别 A～Z",
    "cifar10": "彩色物体图像",
    "forest": "森林覆盖类型（首次需联网）",
}
# 批量大小可用 train.py 的 --batch 单独改。小数据用小批次，大图像用较大的批次。
BATCH = {"iris": 16, "cells": 32, "digits": 64, "letters": 128, "cifar10": 512, "forest": 1024}


def prepare(name):
    """返回项目数据文件的位置。小表保留列名，大数据用 NumPy 二进制格式。"""
    DATA.mkdir(exist_ok=True)
    if name == "letters":
        if not all((LETTER_DIR / f"{part}.csv").is_file()
                   for part in ["validation", "test", *(f"train_{n}" for n in SIZES)]):
            prepare_letters()
        return LETTER_DIR
    path = DATA / (name + (".npz" if name in ("cifar10", "forest") else ".csv"))
    if path.exists():
        return path
    if name == "cifar10":
        from torchvision.datasets import CIFAR10
        # 本机优先读取课程图像。其他电脑缺少原文件时，下载到项目 data 目录。
        local = (COURSE / "cifar-10-batches-py").is_dir()
        base = COURSE if local else DATA
        train = CIFAR10(str(base), train=True, download=not local)
        test = CIFAR10(str(base), train=False, download=False)
        # 原始训练集和官方测试集分开保存，保留 32×32×3 的形状，便于预览。
        np.savez(path, images=train.data, labels=train.targets,
                 test_images=test.data, test_labels=test.targets)
    elif name == "forest":
        # 仅在明确选择 forest 时联网。原标签为 1～7，交叉熵需要从 0 编号。
        x, labels = datasets.fetch_covtype(data_home=str(DATA / "cache"), return_X_y=True)
        np.savez(path, x=x.astype(np.float32), labels=labels.astype(np.int64) - 1)
    else:
        # scikit-learn 自带这三套数据，无须联网。最后一列 label 是正确答案。
        loader = {"iris": datasets.load_iris, "cells": datasets.load_breast_cancer,
                  "digits": datasets.load_digits}[name]
        table = loader(as_frame=True).frame.rename(columns={"target": "label"})
        table.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def load_splits(name, size=SIZES[-1]):
    """返回训练、验证、测试数据，每份都是 (特征, 类别编号)。只用训练部分计算标准化参数。"""
    path = prepare(name)
    if name == "letters":
        import pandas as pd

        def read_part(part):
            # 只读取前 16 个数作为输入，最后一个字母转成 0～25 的正确类别。
            table = pd.read_csv(path / f"{part}.csv")
            answers = table.pop("letter").map(lambda char: ord(char) - ord("A"))
            return table.to_numpy(dtype=np.float32), answers.to_numpy(dtype=np.int64, copy=True)

        x_train, t_train = read_part(f"train_{size}")
        x_val, t_val = read_part("validation")
        x_test, t_test = read_part("test")
        # 每一档只用自己那一份训练数据拟合均值和标准差。
        scale = StandardScaler().fit(x_train).transform
    elif name == "cifar10":
        with np.load(path, allow_pickle=False) as data:
            x, labels = data["images"], data["labels"]
            x_test, t_test = data["test_images"], data["test_labels"]
        # 从官方 5 万训练图中分出 5000 张做验证，官方 1 万测试图保持独立。
        x_train, x_val, t_train, t_val = train_test_split(
            x, labels, test_size=5000, stratify=labels, random_state=SPLIT_SEED
        )
        # 各颜色通道用训练图的统计量归一化。展平后每张图是 3072 个输入。
        mean = x_train.mean(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
        std = x_train.std(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)

        def scale(images):
            features = images.astype(np.float32)
            features -= mean
            features /= std
            return features.reshape(len(features), -1)
    else:
        if name == "forest":
            with np.load(path, allow_pickle=False) as data:
                x, labels = data["x"], data["labels"]
        else:
            table = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32, encoding="utf-8-sig")
            x, labels = table[:, :-1], table[:, -1].astype(np.int64)
        # 先留出约 30%，再平分给验证和测试。stratify 尽量保持每类的比例。
        x_train, other, t_train, other_t = train_test_split(
            x, labels, test_size=0.30, stratify=labels, random_state=SPLIT_SEED
        )
        x_val, x_test, t_val, t_test = train_test_split(
            other, other_t, test_size=0.5, stratify=other_t, random_state=SPLIT_SEED
        )
        # 只允许用 x_train 拟合，避免把验证集或测试集的信息提前告诉模型。
        scale = StandardScaler().fit(x_train).transform

    return (scale(x_train), t_train), (scale(x_val), t_val), (scale(x_test), t_test)


if __name__ == "__main__":
    # 不带参数时准备前五套。也可以只指定一套，例如 python datasets_local.py digits。
    for key in sys.argv[1:] or list(NAMES)[:-1]:
        try:
            print(NAMES[key], prepare(key))
        except (OSError, RuntimeError) as error:
            print(f"{key} 准备失败，其他数据仍可单独使用。原因为 {error}")
