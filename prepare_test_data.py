"""下载实验所需的两个公开文本文件，并检查与原实验一致。已有文件不一致时不覆盖。"""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from prepare_letters import prepare_letters

DATA=Path(__file__).resolve().parent/"data"
SOURCES={
    "tinyshakespeare.txt":(
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"),
    "letterdata.csv":(
        "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/letterdata.csv",
        "8db4f042f6aa77bc3665ac4ca07fd6b7680386d67376eefeec23d25b477b1c06"),
}


def main():
    DATA.mkdir(exist_ok=True)
    for name,(url,digest) in SOURCES.items():
        file=DATA/name
        if file.exists():
            data=file.read_bytes()
        else:
            with urlopen(url,timeout=40) as response:
                data=response.read(2_000_000)
        if sha256(data).hexdigest()!=digest:
            raise ValueError(f"{name} 与原实验不一致，请核对来源和文件内容。")
        if not file.exists():
            with file.open("xb") as handle:
                handle.write(data)
        print("已核对",name)
    parts=("train_500","train_2000","train_8000","train_14000","validation","test")
    if not all((DATA/"letters"/(name+".csv")).is_file() for name in parts):
        prepare_letters()


if __name__=="__main__":
    main()
