from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from rapidocr import RapidOCR


@dataclass(frozen=True)
class Piece:
    text: str
    score: float
    left: float
    right: float
    top: float
    bottom: float

    @property
    def y_center(self) -> float:
        return (self.top + self.bottom) / 2


def recognize(engine: RapidOCR, image) -> list[Piece]:
    """Run OCR; `image` is a file path or a numpy array."""
    result = engine(image)
    if result.boxes is None or result.txts is None:
        return []
    return [
        Piece(str(t), float(s), float(b[:, 0].min()), float(b[:, 0].max()),
              float(b[:, 1].min()), float(b[:, 1].max()))
        for b, t, s in zip(result.boxes, result.txts, result.scores)
    ]


def cluster_rows(pieces: list[Piece]) -> list[list[Piece]]:
    tol = 0.5 * median(p.bottom - p.top for p in pieces)
    rows: list[list[Piece]] = []
    for p in sorted(pieces, key=lambda p: p.y_center):
        if rows and abs(p.y_center - sum(q.y_center for q in rows[-1]) / len(rows[-1])) <= tol:
            rows[-1].append(p)
        else:
            rows.append([p])
    return rows


def column_spans(pieces: list[Piece]) -> list[list[float]]:
    spans: list[list[float]] = []
    for left, right in sorted((p.left, p.right) for p in pieces):
        if spans and left <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], right)
        else:
            spans.append([left, right])
    return spans


def build_grid(pieces: list[Piece]) -> list[list[str]]:
    if not pieces:
        return []
    spans = column_spans(pieces)
    grid: list[list[str]] = []
    for row in cluster_rows(pieces):
        cells = [""] * len(spans)
        for p in sorted(row, key=lambda p: p.left):
            col = next(i for i, (lo, hi) in enumerate(spans) if lo <= p.left <= hi)
            cells[col] = f"{cells[col]} {p.text}".strip()
        if grid and not cells[0]:  # empty first cell: continuation of the row above
            grid[-1] = [f"{a} {b}".strip() for a, b in zip(grid[-1], cells)]
        else:
            grid.append(cells)
    return grid


def main() -> None:
    parser = argparse.ArgumentParser(description="OCR a table crop into JSON.")
    parser.add_argument("image", type=Path)
    args = parser.parse_args()

    pieces = recognize(RapidOCR(), str(args.image))
    grid = build_grid(pieces)
    out = {
        "n_rows": len(grid),
        "n_cols": len(grid[0]) if grid else 0,
        "min_confidence": round(min((p.score for p in pieces), default=0.0), 2),
        "rows": grid,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()