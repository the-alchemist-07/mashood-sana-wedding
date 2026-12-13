"""Tile the indexer's thumbnails into numbered contact sheets (for picking hero shots)."""
import os, sys
from PIL import Image, ImageDraw

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
files = sorted(f for f in os.listdir(src) if f.endswith('.jpg'))
COLS, ROWS, CELL_W, CELL_H = 8, 6, 240, 250
per = COLS * ROWS
for s in range(0, len(files), per):
    sheet = Image.new('RGB', (COLS * CELL_W, ROWS * CELL_H), 'white')
    d = ImageDraw.Draw(sheet)
    for k, f in enumerate(files[s:s + per]):
        im = Image.open(os.path.join(src, f))
        im.thumbnail((CELL_W - 8, CELL_H - 30))
        x, y = (k % COLS) * CELL_W, (k // COLS) * CELL_H
        sheet.paste(im, (x + (CELL_W - im.width) // 2, y + 4))
        d.text((x + 6, y + CELL_H - 22), f.split('_')[0], fill='black')
    sheet.save(os.path.join(dst, f'sheet_{s // per:02d}.jpg'), quality=80)
print(len(files), 'thumbs')
