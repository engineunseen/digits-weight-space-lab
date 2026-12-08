#!/usr/bin/env python3
"""
Python reference implementation of the 28x28 distortion families
(narrow, wide, rot45, rot90, shear, thick) matching experiment/distortions.ts.
"""

import math


def sample_bilinear(src: list[float], sx: float, sy: float) -> float:
    if sx < -0.5 or sx > 27.5 or sy < -0.5 or sy > 27.5:
        return 0.0
    x0 = math.floor(sx)
    y0 = math.floor(sy)
    wx = sx - x0
    wy = sy - y0

    def get(x: int, y: int) -> float:
        if x < 0 or x >= 28 or y < 0 or y >= 28:
            return 0.0
        return src[y * 28 + x]

    v00 = get(x0, y0)
    v10 = get(x0 + 1, y0)
    v01 = get(x0, y0 + 1)
    v11 = get(x0 + 1, y0 + 1)
    return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v10) + wy * ((1.0 - wx) * v01 + wx * v11)


def apply_distortion_28x28(src: list[float], family: str) -> list[float]:
    cx, cy = 13.5, 13.5
    out = [0.0] * 784

    if family == "thick":
        for y in range(28):
            for x in range(28):
                m = 0.0
                for dy in (-1, 0, 1):
                    ny = y + dy
                    if 0 <= ny < 28:
                        for dx in (-1, 0, 1):
                            nx = x + dx
                            if 0 <= nx < 28:
                                v = src[ny * 28 + nx]
                                if v > m:
                                    m = v
                out[y * 28 + x] = min(1.0, 0.8 * m + 0.2 * src[y * 28 + x])
        return out

    if family == "rot90":
        for y in range(28):
            for x in range(28):
                out[y * 28 + x] = src[(27 - x) * 28 + y]
        return out

    cos45 = math.sqrt(0.5)
    sin45 = math.sqrt(0.5)
    for y in range(28):
        dy = y - cy
        for x in range(28):
            dx = x - cx
            if family == "narrow":
                sx, sy = cx + dx / 0.55, float(y)
            elif family == "wide":
                sx, sy = cx + dx / 1.45, float(y)
            elif family == "rot45":
                sx = cx + dx * cos45 + dy * sin45
                sy = cy - dx * sin45 + dy * cos45
            elif family == "shear":
                sx, sy = cx + dx - 0.5 * dy, float(y)
            else:
                raise ValueError(f"Unknown distortion family: {family}")
            out[y * 28 + x] = sample_bilinear(src, sx, sy)
    return out
