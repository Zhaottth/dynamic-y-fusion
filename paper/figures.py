"""Generate the two vector figures for Markdown and PDF from the published records."""
from csv import DictReader
from html import escape
from pathlib import Path
from statistics import mean

from reportlab.lib.colors import HexColor

HERE = Path(__file__).resolve().parent
SCORES = HERE.parent / "results/hybrid_20261225_120328_846425/scores.csv"
INK, TEAL, ORANGE, MUTED = "#132B41", "#00766C", "#B65025", "#50667A"
PALE, GRID = "#E1F4F0", "#CED9DF"


class Figure:
    """Draw the same primitives into ReportLab and an accessible standalone SVG."""

    def __init__(self, pdf, name, height, title):
        self.pdf, self.name, self.h = pdf, name, height
        self.xml = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{2*height}" '
                    f'viewBox="0 0 500 {height}" role="img"><title>{escape(title)}</title>',
                    f'<rect width="500" height="{height}" fill="white"/>']

    def finish(self):
        path = HERE / "figures" / (self.name + ".svg")
        path.parent.mkdir(exist_ok=True)
        path.write_text("\n".join(self.xml + ["</svg>", ""]), encoding="utf8", newline="\n")

    def line(self, x, y, u, v, color=GRID, w=1):
        self.xml.append(f'<path d="M{x:g} {y:g} L{u:g} {v:g}" fill="none" stroke="{color}" stroke-width="{w}"/>')
        self.pdf.setStrokeColor(HexColor(color))
        self.pdf.setLineWidth(w)
        self.pdf.line(x, self.h-y, u, self.h-v)

    def txt(self, x, y, value, size=10, color=INK, anchor="middle", bold=False):
        self.xml.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
                        f'font-weight="{700 if bold else 400}" font-family="Arial,Microsoft YaHei,Noto Sans CJK SC,sans-serif">'
                        f'{escape(value)}</text>')
        self.pdf.setFont("YB" if bold else "Y", size)
        self.pdf.setFillColor(HexColor(color))
        fn = {"middle": self.pdf.drawCentredString, "start": self.pdf.drawString, "end": self.pdf.drawRightString}
        fn[anchor](x, self.h-y, value)

    def box(self, x, y, w, h, fill, label, color=INK):
        self.xml.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{fill}"/>')
        self.pdf.setFillColor(HexColor(fill))
        self.pdf.roundRect(x, self.h-y-h, w, h, 3, fill=1, stroke=0)
        self.txt(x+w/2, y+h/2+3.4, label, 9.6, color, bold=True)

    def dot(self, x, y, color, diamond=False):
        p = self.pdf
        p.setFillColor(HexColor(color))
        if not diamond:
            self.xml.append(f'<circle cx="{x:g}" cy="{y:g}" r="2.9" fill="{color}"/>')
            p.circle(x, self.h-y, 2.9, fill=1, stroke=0)
            return
        self.xml.append(f'<path d="M{x:g} {y-5:g} l5 5 -5 5 -5 -5 Z" fill="{color}"/>')
        path = p.beginPath()
        path.moveTo(x, self.h-y+5)
        for u, v in [(5, 0), (0, -5), (-5, 0)]:
            path.lineTo(x+u, self.h-y+v)
        path.close()
        p.drawPath(path, fill=1, stroke=0)

    def arrow(self, x, y, u, v):
        self.line(x, y, u, v, MUTED)
        for s in (-1, 1):
            self.line(u-4, v+s*2, u, v, MUTED)


def effects(pdf):
    fig = Figure(pdf, "effects", 156, "逐位置 Y 相对参照模型的准确率差（百分点）")
    with SCORES.open(encoding="utf-8-sig", newline="") as file:
        a = {(r["variant"], r["seed"]): float(r["accuracy"]) for r in DictReader(file)}
    def pos(d):
        return 139 + d * 206
    for d in (-.2, 0, .4, .8, 1.2, 1.4):
        fig.line(pos(d), 21, pos(d), 135, MUTED if d == 0 else GRID, 1.1 if d == 0 else .55)
        fig.txt(pos(d), 149, f"{d:g}", 8, MUTED)
    fig.txt(0, 12, "参照模型", 9, MUTED, "start")
    fig.txt(259, 12, "准确率差（百分点）", 9, MUTED)
    fig.txt(498, 12, "均值", 9, MUTED, "end")
    pairs = [("plain_drop", "Transformer"), ("lstm", "普通 LSTM"), ("half", "固定各半"), ("static", "静态比例")]
    for i, (v, label) in enumerate(pairs):
        y = 34 + 28.6*i
        ds = [a["dynamic", s] - a[v, s] for s in ("42", "11", "22", "33")]
        fig.txt(0, y+3, label, 10, INK, "start")
        fig.line(pos(min(ds)), y, pos(max(ds)), y, "#99CABF", 1.25)
        for d, dy in zip(ds, (-4, 4, -4, 4)):
            fig.dot(pos(d), y+dy, TEAL)
        fig.dot(pos(mean(ds)), y, ORANGE, True)
        fig.txt(498, y+3, f"{mean(ds):+.3f}", 10, ORANGE, "end", True)
    fig.finish()


def block(pdf):
    f = Figure(pdf, "block", 113, "两条分支同时为门控和混合提供输入")
    f.box(0, 40, 47, 32, INK, "输入 X", "#FFFFFF")
    f.line(47, 56, 60, 56, MUTED)
    f.line(60, 20, 60, 92, MUTED)
    for y, name, color in ((20, "LSTM", PALE), (92, "因果自注意力", "#E6EFFA")):
        f.arrow(60, y, 75, y)
        f.box(75, y-14, 87, 28, color, name)
        f.arrow(162, y, 177, y)
        f.box(177, y-14, 88, 28, color, "投影与归一化")
        f.arrow(265, y, 376, y)
        f.line(278, y, 278, 56, MUTED)
    f.arrow(278, 56, 293, 56)
    f.box(293, 42, 65, 28, "#FFE9DA", "门控 Y", ORANGE)
    f.txt(321, 15, "L", 10, MUTED, bold=True)
    f.txt(321, 87, "A", 10, MUTED, bold=True)
    f.arrow(358, 56, 376, 56)
    f.box(376, 6, 51, 100, TEAL, "混合 M", "#FFFFFF")
    f.arrow(427, 56, 440, 56)
    f.box(440, 34, 60, 44, "#EAF0F3", "残差与 FFN")
    f.finish()
