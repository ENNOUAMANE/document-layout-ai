from __future__ import annotations

import sys

from rapidocr import RapidOCR

image_path = sys.argv[1]
engine = RapidOCR()
result = engine(image_path)

boxes = result.boxes if result.boxes is not None else []
txts = result.txts or []
scores = result.scores or []

rows = []
for box, text, score in zip(boxes, txts, scores):
    left = float(box[:, 0].min())
    top = float(box[:, 1].min())
    rows.append((round(top), round(left), text, float(score)))

print(f"{len(rows)} text pieces, {result.elapse:.2f}s")
for top, left, text, score in sorted(rows):
    print(f"y={top:4d} x={left:4d} conf={score:.2f}  {text}")