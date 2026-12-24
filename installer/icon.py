"""Draws Segue.ico (one level falling as another rises) and the picture beside the setup pages.

Usage: icon.py ICO BMP
"""
import sys

from PIL import Image, ImageDraw

N = 1024
im = Image.new("RGBA", (N, N), (0, 0, 0, 0))
d = ImageDraw.Draw(im)
d.rounded_rectangle((16, 16, N - 16, N - 16), 220, fill="#202228")
for i in range(5):
    x = 172 + i * 170
    for level, colour in ((5 - i, "#ff5a6e"), (i + 1, "#f2f2f4")):
        h = level * 62
        top = N // 2 - 14 - h * 1 if colour == "#ff5a6e" else N // 2 + 14
        d.rounded_rectangle((x - 46, top, x + 46, top + h), 40, fill=colour)
im.resize((256, 256), Image.LANCZOS).save(
    sys.argv[1], sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])

side = Image.new("RGB", (164 * 4, 314 * 4), "#16171b")
mark = im.resize((440, 440), Image.LANCZOS)
side.paste(mark, ((side.width - 440) // 2, 300), mark)
side.resize((164, 314), Image.LANCZOS).save(sys.argv[2])
