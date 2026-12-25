"""使用方法：在项目目录运行 python prepare_letters.py，按固定种子重建字母数据分组。
原始 CSV 已下载到 data/letterdata.csv。此脚本保留原表，重新写入 data/letters/ 内的派生表。
来源 Slate, D. (1991). Letter Recognition. UCI. https://doi.org/10.24432/C5ZP40  (CC BY 4.0)
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent / "data"  # 原始数据位置，随项目目录移动。
LETTER_DIR = BASE / "letters"                     # 切分结果单独存放，原始文件保持不动。
SIZES = (500, 2000, 8000, 14000)               # 从小到大，前一档是后一档的子集。
SPLIT_SEED = 42                                 # 控制随机分组，做模型对照时保持不变。


def prepare_letters():
    """按 16 个输入特征去重，防止相同的输入同时出现在训练和测试中。"""
    source = BASE / "letterdata.csv"
    frame = pd.read_csv(source)
    label = "letter"  # 第一列存储字母答案，不要把它当作输入特征。
    features = frame.columns[1:].tolist()
    if frame.shape != (20000, 17) or frame.columns[0] != label or frame.isna().any().any():
        raise ValueError("原始文件应包含 20000 行、1 列字母和 16 列完整的特征。")
    if set(frame[label]) != set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") or not frame[features].isin(range(16)).all().all():
        raise ValueError("字母必须覆盖 A～Z，特征应为 0～15 的整数。")
    unique = frame.drop_duplicates(subset=features)
    if len(unique) != len(frame.drop_duplicates()):
        raise ValueError("发现同一组特征对应多个字母，需先检查冲突。")
    print(f"原始 {len(frame):,} 行，重复 {len(frame)-len(unique):,} 行，保留 {len(unique):,} 行。")

    def take(table, count):
        # 分层抽取，让每一份都包含 26 个字母，且各字母占比接近原表。
        return train_test_split(table, train_size=count, random_state=SPLIT_SEED,
                                stratify=table[label])

    # 先确定最大训练集，再分配固定的验证、测试数据。本项目自定义划分，和原论文口径不同。
    pool, other = take(unique, SIZES[-1])
    validation, test = take(other, 2000)
    parts = {"validation": validation, "test": test}
    for size in reversed(SIZES):
        if len(pool) > size:
            pool, _ = take(pool, size)
        parts[f"train_{size}"] = pool

    LETTER_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in parts.items():
        # 把字母答案移到最后，表格左侧 16 列都可以直接输入网络。
        table[features + [label]].to_csv(LETTER_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(f"{name}.csv  {len(table):,} 条，{table[label].nunique()} 类")


if __name__ == "__main__":
    prepare_letters()
