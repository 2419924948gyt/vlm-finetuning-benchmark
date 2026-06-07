from __future__ import annotations

import struct
import zlib
from pathlib import Path


WIDTH = 512
HEIGHT = 320


def main() -> None:
    image_dir = Path("images")
    image_dir.mkdir(parents=True, exist_ok=True)
    _write_png(image_dir / "sample_001.png", _scene_new_building())
    _write_png(image_dir / "sample_002.png", _scene_water_body())
    print("Wrote sample images to images/")


def _scene_new_building() -> list[list[tuple[int, int, int]]]:
    canvas = _base_canvas()
    _rect(canvas, 40, 48, 226, 244, (92, 126, 92))
    _rect(canvas, 286, 48, 472, 244, (93, 126, 92))
    _roads(canvas)
    _rect(canvas, 342, 124, 410, 178, (184, 188, 180))
    _rect_outline(canvas, 286, 48, 472, 244, (210, 50, 48), 4)
    _label_bar(canvas, 40, 258, 226, "before")
    _label_bar(canvas, 286, 258, 472, "after")
    return canvas


def _scene_water_body() -> list[list[tuple[int, int, int]]]:
    canvas = _base_canvas()
    _rect(canvas, 40, 48, 226, 244, (98, 130, 88))
    _rect(canvas, 286, 48, 472, 244, (98, 130, 88))
    _ellipse(canvas, 88, 104, 182, 188, (58, 122, 168))
    _ellipse(canvas, 334, 106, 430, 190, (58, 122, 168))
    _roads(canvas)
    _rect_outline(canvas, 286, 48, 472, 244, (210, 50, 48), 4)
    _label_bar(canvas, 40, 258, 226, "before")
    _label_bar(canvas, 286, 258, 472, "after")
    return canvas


def _base_canvas() -> list[list[tuple[int, int, int]]]:
    return [[(224, 228, 218) for _ in range(WIDTH)] for _ in range(HEIGHT)]


def _roads(canvas: list[list[tuple[int, int, int]]]) -> None:
    for offset in range(-4, 5):
        _line(canvas, 40, 200 + offset, 226, 92 + offset, (154, 146, 128))
        _line(canvas, 286, 200 + offset, 472, 92 + offset, (154, 146, 128))


def _rect(canvas: list[list[tuple[int, int, int]]], x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
    for y in range(max(0, y0), min(HEIGHT, y1)):
        for x in range(max(0, x0), min(WIDTH, x1)):
            canvas[y][x] = color


def _rect_outline(
    canvas: list[list[tuple[int, int, int]]],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
    width: int,
) -> None:
    _rect(canvas, x0, y0, x1, y0 + width, color)
    _rect(canvas, x0, y1 - width, x1, y1, color)
    _rect(canvas, x0, y0, x0 + width, y1, color)
    _rect(canvas, x1 - width, y0, x1, y1, color)


def _ellipse(canvas: list[list[tuple[int, int, int]]], x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2
    rx = (x1 - x0) / 2
    ry = (y1 - y0) / 2
    for y in range(y0, y1):
        for x in range(x0, x1):
            if ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1:
                canvas[y][x] = color


def _line(canvas: list[list[tuple[int, int, int]]], x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
    steps = max(abs(x1 - x0), abs(y1 - y0))
    for index in range(steps + 1):
        t = index / max(1, steps)
        x = round(x0 + (x1 - x0) * t)
        y = round(y0 + (y1 - y0) * t)
        if 0 <= x < WIDTH and 0 <= y < HEIGHT:
            canvas[y][x] = color


def _label_bar(canvas: list[list[tuple[int, int, int]]], x0: int, y0: int, x1: int, label: str) -> None:
    _rect(canvas, x0, y0, x1, y0 + 24, (52, 58, 64))
    marker_color = (235, 236, 230) if label == "before" else (245, 210, 92)
    _rect(canvas, x0 + 12, y0 + 8, x0 + 34, y0 + 16, marker_color)


def _write_png(path: Path, canvas: list[list[tuple[int, int, int]]]) -> None:
    raw = b"".join(b"\x00" + b"".join(bytes(pixel) for pixel in row) for row in canvas)
    payload = _chunk(b"IHDR", struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 2, 0, 0, 0))
    payload += _chunk(b"IDAT", zlib.compress(raw, level=9))
    payload += _chunk(b"IEND", b"")
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + payload)


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


if __name__ == "__main__":
    main()
