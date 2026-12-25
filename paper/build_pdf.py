"""Render the Markdown manuscript and both vector figures. See BUILD.md."""
import os
import re
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from figures import HERE, INK, TEAL, MUTED, GRID, PALE, effects, block

URL = "https://github.com/Zhaottth/dynamic-y-fusion"
OUT = HERE.parent / "output/pdf/dynamic-y-fusion.pdf"
W, H = A4
L = (W - 500) / 2
R = W - L
PAGES = (HERE / "README.md").read_text(encoding="utf8").strip().split("\n---\n")
TITLE = PAGES[0].splitlines()[0].removeprefix("# ")
BYLINE = PAGES[0].splitlines()[2]
AUTHOR = BYLINE.split('　·　', 1)[0]
TOPICS = ["摘要与研究问题", "模型结构", "实验设计与结果", "配对分析", "上下文与成本", "讨论与参考文献"]
FONT_DIR = Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts"
for name, key, filename in (("Y", "DY_FONT", "msyh.ttc"), ("YB", "DY_BOLD", "msyhbd.ttc")):
    pdfmetrics.registerFont(TTFont(name, os.getenv(key, str(FONT_DIR / filename))))
width = pdfmetrics.stringWidth


def text(x, y, val, size, font="Y", fill=INK, align="left"):
    c.setFont(font, size)
    c.setFillColor(HexColor(fill))
    {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}[align](x, y, val)


def rect(x, y, w, h, fill):
    c.setFillColor(HexColor(fill))
    c.rect(x, y, w, h, fill=1, stroke=0)


def line(y, fill=GRID):
    rect(L, y, 500, .6, fill)


def link(url, x, y, w, h):
    if url.startswith("../"):
        url = URL + "/blob/v1.0.0/" + url[3:]
    c.linkURL(url, (x, y-2, x+w, y+h), relative=1, thickness=0)


def inline(val):
    start = 0
    for match in re.finditer(r"\[([^\]]+)\]\(([^)]+)\)", val):
        yield val[start:match.start()], ""
        yield match[1], match[2]
        start = match.end()
    yield val[start:], ""


def wrap(s, size, limit):
    rows, parts, used = [], [], 0
    for val, url in inline(s):
        for word in re.findall(r"\d{1,3}(?:,\d{3})+|[\w.+%/_\-]+|.", val.replace(chr(96), ""), re.ASCII):
            w = width(word, "Y", size)
            if used + w > limit and parts:
                move = []
                if word in "。；，、：）”》？]！%." or parts[-1][0] in "（“《[":
                    move = [parts.pop()]
                rows.append(parts)
                parts, used = move, sum(t[2] for t in move)
            if not parts and word == " ":
                continue
            parts.append((word, url, w))
            used += w
    if parts:
        rows.append(parts)
    return rows


def para(val, y, size, leading, fill=INK, left=0):
    for row in wrap(val, size, 500-left):
        x = L + left
        parts = []
        for tok, url, w in row:
            if not parts or parts[-1][1] != url:
                parts.append(["", url, 0])
            parts[-1][0] += tok
            parts[-1][2] += w
        for phrase, target, w in parts:
            text(x, y-size, phrase, size, "Y", TEAL if target else fill)
            if target:
                link(target, x, y-size, w, size)
            x += w
        y -= leading
    return y


def table(lines, y, n, h):
    cols = {1: [142, 90, 110, 78, 80], 2: [100, 66, 66, 66, 66, 136],
            3: [98, 98, 92, 103, 109], 4: [94]+[58]*7, 5: [96, 80, 84, 80, 80, 80]}[n]
    rows = [[k.strip() for k in r.strip("|").split("|")] for r in lines if not r.startswith("| ---")]
    for i, row in enumerate(rows):
        assert len(row) == len(cols)
        bg = INK if not i else PALE if row[0] in ("逐位置 Y", "混合 · 逐位置 Y") else (
            "#F1F6F8" if i%2 == 0 else "#FFFFFF")
        rect(L, y-h, 500, h, bg)
        if n == 1 and i in (4, 8):
            line(y, "#9FADB6")
        x = L
        for j, (cell, w) in enumerate(zip(row, cols)):
            bold = "**" in cell
            font = "YB" if bold or not i else "Y"
            val = cell.replace("**", "")
            sz = 9.6 if i else 9.2
            while width(val, font, sz) > w-12:
                sz -= .15
            assert sz > 7.4
            left = j == 0 or (n == 1 and j == 1)
            text(x+6 if left else x+w-6, y-h/2-.34*sz, val, sz, font,
                 "#FFFFFF" if not i else TEAL if bold else INK, "left" if left else "right")
            x += w
        y -= h
    line(y)
    return y-7


def header(i):
    topic = TOPICS[i-1]
    c.bookmarkPage(str(i))
    c.addOutlineEntry(topic, str(i))
    rect(L, H-38, 4, 10, TEAL)
    text(L+11, H-37, "DYNAMIC Y FUSION", 9.4, "YB", TEAL)
    text(R, H-37, f"0{i}    /    {topic}", 8.9, "Y", MUTED, "right")
    line(H-47)
    line(44)
    text(L, 27, "github.com/Zhaottth/dynamic-y-fusion", 8.4, "Y", TEAL)
    link(URL, L, 27, 174, 9)
    text(R, 27, f"CC BY 4.0      /      v1.0.0             {i}   /   6", 8.3, "Y", MUTED, "right")


def render(i, page):
    header(i)
    size, leading, rowheight, gap = [
        (11.2, 20.2, 20, 10), (11.3, 21.0, 20, 11), (11.0, 19.0, 21.6, 9),
        (10.9, 18.9, 22.0, 8), (10.9, 18.8, 21.6, 8), (11.1, 20.0, 19, 10)][i-1]
    y = H-62
    for item in page.strip().split("\n\n"):
        if item.startswith("# "):
            main, sub = TITLE.split("？")
            text(L, y-27, main+"？", 26, "YB")
            text(L, y-55, sub, 17, "YB", TEAL)
            y -= 78
        elif item == BYLINE:
            text(L, y-8, item, 9.5, "Y", MUTED)
            y -= 27
        elif item.startswith("[下载"):
            continue
        elif item.startswith("## "):
            text(L, y-16, item[3:], 15.2, "YB", INK)
            y -= 31
        elif item.startswith("### "):
            text(L, y-12, item[4:], 11.5, "YB", TEAL)
            y -= 23
        elif item.startswith("$$"):
            eq = ("s = (U · L + V · A) / √80 + b           Y = 1 + tanh(s)"
                  if "tanh" in item else "α = Y / 2                     M = α L + (1 − α) A")
            rect(L, y-28, 500, 28, "#F1F6F8")
            text(W/2, y-18, eq, 11.1, "YB", INK, "center")
            y -= 28 if "tanh" in item else 39
        elif item.startswith("!["):
            fn, h = (effects, 156) if "effects" in item else (block, 113)
            c.saveState()
            c.translate(L, y-h)
            fn(c)
            c.restoreState()
            y -= h+7
        elif item.startswith("> "):
            start = y
            y = para(item[2:], y, 9.2, 14.6, MUTED, left=9)
            rect(L, y+3, 1.8, start-y-4, TEAL)
            y -= gap+3
        elif item.startswith("|"):
            n = {3: 1, 4: 2 if "参照模型" in item else 3, 5: 4 if "前文字符数" in item else 5}[i]
            y = table(item.splitlines(), y, n, rowheight)
        elif re.match(r"\[\d\]", item):
            text(L, y-9.2, item[:3], 9, "YB", TEAL)
            y = para(item[4:], y, 9.5, 14.8, left=20) - 6
        else:
            y = para(item, y, size, leading)-gap
    print(f"Page {i}: end at {y:.1f} pt")
    c.showPage()
    return y


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True, parents=True)
    c = Canvas(str(OUT), pagesize=A4, invariant=1, pageCompression=1)
    c.setTitle(TITLE)
    c.setAuthor(AUTHOR)
    c.setSubject("Dynamic Y Fusion | Tiny Shakespeare | CC BY 4.0")
    ends = [render(i, part) for i, part in enumerate(PAGES, 1)]
    c.save()
    if len(ends) != 6 or min(ends) < 47:
        raise ValueError("Page break or footer collision. Inspect the generated PDF.")
