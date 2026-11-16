#!/usr/bin/env python3
"""Script de conception de l'icône OELL : fil sépia et trois disques (or, crème, or profond) sur ébène.

Une seule définition géométrique (viewBox 108 x 108, celle de l'icône adaptative Android) sert à produire :
  - une image PNG à n'importe quelle taille, par défaut 8192 x 8192 (« 8K ») ;
  - une icône de boutique 512 x 512 ;
  - le fichier SVG vectoriel.
Le rendu est calculé par distances signées (anticrénelage exact, sans dépendance à Cairo) : Pillow et numpy suffisent
(Termux : pkg install python-numpy python-pillow).

Usage :  python3 icon/make_icon.py                      # écrit icon/oell-icon-8k.png, -512.png et .svg
         python3 icon/make_icon.py --size 2048 --out /tmp/test.png --no-store --no-svg
"""
import argparse
import os

import numpy as np
from PIL import Image

VIEWBOX = 108.0
BG = "#0B0B0C"
LINE = {"points": [(38, 72), (54, 54), (70, 36)], "width": 3.0, "color": "#A37033"}
# (cx, cy, rayon, couleur de base, couleur du reflet, centre du dégradé, rayon du dégradé, couleur du liseré, opacité du liseré)
CIRCLES = [
    (38, 72, 7, "#D4AF37", "#F0D67F", (35.5, 69), 10, "#F3E5AB", 0.45),
    (54, 54, 9, "#F3E5AB", "#FFF8DE", (51, 50), 13, "#FFFFFF", 0.45),
    (70, 36, 11, "#C59B27", "#E4C057", (66, 31), 16, "#F3E5AB", 0.45),
]
RIM_WIDTH = 0.5


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)


def segment_distance(x, y, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    t = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
    return np.hypot(x - (ax + t * dx), y - (ay + t * dy))


def render(size, rows_per_chunk=64):
    s = size / VIEWBOX                                   # pixels par unité
    out = np.empty((size, size, 3), dtype=np.uint8)
    bg, sepia = rgb(BG), rgb(LINE["color"])
    xs = (np.arange(size, dtype=np.float32) + 0.5) / s
    pts = LINE["points"]
    for y0 in range(0, size, rows_per_chunk):
        y1 = min(size, y0 + rows_per_chunk)
        ys = (np.arange(y0, y1, dtype=np.float32) + 0.5) / s
        X, Y = np.meshgrid(xs, ys)
        col = np.broadcast_to(bg, X.shape + (3,)).copy()

        d = np.minimum(segment_distance(X, Y, pts[0], pts[1]), segment_distance(X, Y, pts[1], pts[2])) - LINE["width"] / 2
        cov = np.clip(0.5 - d * s, 0.0, 1.0)[..., None]
        col = col * (1 - cov) + sepia * cov

        for cx, cy, r, base, hi, (gx, gy), gr, rim, rim_a in CIRCLES:
            dist = np.hypot(X - cx, Y - cy)
            cov = np.clip(0.5 - (dist - r) * s, 0.0, 1.0)[..., None]
            g = np.clip(np.hypot(X - gx, Y - gy) / gr, 0.0, 1.0)[..., None]
            fill = rgb(hi) * (1 - g) + rgb(base) * g
            col = col * (1 - cov) + fill * cov
            band = np.clip(0.5 + (RIM_WIDTH / 2 - np.abs(dist - (r - RIM_WIDTH / 2))) * s, 0.0, 1.0)[..., None] * rim_a
            col = col * (1 - band) + rgb(rim) * band

        out[y0:y1] = np.clip(col + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGB")


def svg():
    defs, shapes = [], []
    for i, (cx, cy, r, base, hi, (gx, gy), gr, rim, rim_a) in enumerate(CIRCLES):
        defs.append(
            f'<radialGradient id="g{i}" gradientUnits="userSpaceOnUse" cx="{gx}" cy="{gy}" r="{gr}">'
            f'<stop offset="0" stop-color="{hi}"/><stop offset="1" stop-color="{base}"/></radialGradient>'
        )
        shapes.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="url(#g{i})"/>')
        shapes.append(
            f'<circle cx="{cx}" cy="{cy}" r="{r - RIM_WIDTH / 2}" fill="none" stroke="{rim}" '
            f'stroke-opacity="{rim_a}" stroke-width="{RIM_WIDTH}"/>'
        )
    pts = " ".join(f"{x},{y}" for x, y in LINE["points"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 108 108" width="1024" height="1024">\n'
        f'  <defs>{"".join(defs)}</defs>\n'
        f'  <rect width="108" height="108" fill="{BG}"/>\n'
        f'  <polyline points="{pts}" fill="none" stroke="{LINE["color"]}" stroke-width="{LINE["width"]}" '
        f'stroke-linecap="round" stroke-linejoin="round"/>\n  ' + "\n  ".join(shapes) + "\n</svg>\n"
    )


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=int, default=8192, help="côté du PNG principal, en pixels (défaut 8192)")
    ap.add_argument("--out", default=os.path.join(here, "oell-icon-8k.png"))
    ap.add_argument("--no-store", action="store_true", help="ne pas écrire l'icône de boutique 512 x 512")
    ap.add_argument("--no-svg", action="store_true", help="ne pas écrire le SVG")
    args = ap.parse_args()

    img = render(args.size)
    img.save(args.out, optimize=False)
    print(f"{args.out} : {img.size[0]} x {img.size[1]}")
    if not args.no_store:
        store = os.path.join(here, "oell-icon-512.png")
        img.resize((512, 512), Image.LANCZOS).save(store)
        print(f"{store} : 512 x 512")
    if not args.no_svg:
        path = os.path.join(here, "oell-icon.svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write(svg())
        print(path)


if __name__ == "__main__":
    main()
