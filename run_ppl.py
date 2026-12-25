"""从头运行，一次创建一个目录，保留旧结果。"""
from pathlib import Path
from datetime import datetime
import subprocess
import sys


def main():
    root=Path(__file__).resolve().parent
    results=root/"results"
    folder=results/f"ppl_{datetime.now():%Y%m%d_%H%M%S_%f}"
    prior=sorted(p for p in results.glob("memory_*") if (p/"scores.csv").is_file())
    def run(script,*args):
        subprocess.run([sys.executable,"-X","utf8","-u",str(root/script),str(folder),*map(str,args)],
                       check=True,cwd=root)
    run("train_ppl.py")
    run("score_ppl.py",*prior[-1:])
    run("report_ppl.py")


if __name__=="__main__":
    main()
