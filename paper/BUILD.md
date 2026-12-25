# 从原稿生成论文

[论文原稿](README.md) 是 GitHub 阅读版，分隔线表示 PDF 的分页。出版文件位于 [output/pdf](../output/pdf/dynamic-y-fusion.pdf)。在仓库根目录执行下列命令，数据核对和排版都无需显卡。

```sh
python verify_paper.py
python -m pip install reportlab==4.4.10
python paper/build_pdf.py
```

构建脚本读取 Markdown 中的段落和表格，按六页版式生成 PDF，同时输出两个 SVG。图 1 从 [逐次成绩](../results/hybrid_20261225_120328_846425/scores.csv) 重新计算配对差。图 2 的结构对应 [混合层实现](../hybrid_y.py)。两条展示公式在排版脚本中用点积写法绘制，修改数学定义时请同时修改源文与脚本。

原版使用 Windows 的 Microsoft YaHei 常规和粗体。其他系统可通过环境变量 `DY_FONT` 和 `DY_BOLD` 传入具备中文字形的 TrueType 字体路径。更换字体可能改变换行，脚本会检查正文是否侵入页脚。字体文件不随源码分发。

论文及图表采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，程序采用 [MIT](../LICENSE)。
