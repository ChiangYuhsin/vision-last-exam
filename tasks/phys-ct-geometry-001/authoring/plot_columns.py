"""Render a static diagnostic directly from the public column audit."""

import json
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
INK, DIM, BORDER = "#142839", "#445b6b", "#d7e0e5"
TEAL, RED = "#00776e", "#b54319"
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="692" viewBox="0 0 1000 692" role="img">',
    "<title>Measured crop origins and the adjacent columns submitted by the independent agent</title>",
    "<desc>Two local score profiles peak one column left of the submissions. Pixel evidence has both signs in each view.</desc>",
    '<rect width="1000" height="692" fill="#fff"/>',
    '<g font-family="DejaVu Sans, sans-serif">',
]


def label(x, y, text, size=14, color=DIM, anchor="start", weight=400):
    svg.append(
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{escape(str(text))}</text>'
    )


def mix(a, b, k):
    rgb = (
        round((1 - k) * int(a[i : i + 2], 16) + k * int(b[i : i + 2], 16))
        for i in [1, 3, 5]
    )
    return "#" + "".join(f"{v:02x}" for v in rgb)


def ordinate(score):
    return 310 - 1600 * (score - 0.84)


data = json.loads((HERE / "column_audit.json").read_text())
label(
    36, 40, "Can the data distinguish adjacent detector columns?", 25, INK, weight=700
)
label(
    36,
    70,
    "Correlation at fixed view and row, maximizing over reflections and circular shifts.",
    17,
)
for i, (view, detail) in enumerate(sorted(data.items())):
    _, x, y, _, _ = detail["first_occurrence"]
    x0 = 80 + 484 * i
    label(x0, 113, f"View {view}   /   row {y}", 19, INK, weight=700)
    for tick in [84, 87, 90, 93]:
        z = ordinate(tick / 100)
        svg.append(f'<path d="M{x0} {z:.1f}h384" stroke="{BORDER}"/>')
        label(x0 - 9, round(z) + 5, f"{tick / 100:.2f}", 13, anchor="end")
    scores = detail["base"]["x_profile"]
    points = [
        (x0 + 12 + 60 * j, ordinate(scores[u - 45]), u)
        for j, u in enumerate(range(x - 3, x + 4))
    ]
    path = " ".join(f"{a},{b:.1f}" for a, b, _ in points)
    svg.append(
        f'<polyline points="{path}" stroke="#7890a3" fill="none" stroke-width="2.5"/>'
    )
    for a, b, u in points:
        c = TEAL if u == x else RED if u == x + 1 else DIM
        r = 7 if u in [x, x + 1] else 4
        svg.append(f'<circle cx="{a}" cy="{b:.1f}" r="{r}" fill="{c}"/>')
        label(a, 334, u, 15, c, "middle", 700 if r == 7 else 400)
        if r == 7:
            label(
                a + (-4 if u == x else 4),
                round(b) - 14,
                "True" if u == x else "Blind",
                15,
                c,
                "end" if u == x else "start",
                700,
            )
    evidence = detail["neighbor_pixel_evidence"][str(x + 1)]
    label(
        x0 + 192,
        367,
        f"Left edge x   ·   score difference {evidence['gap']:+.6f}",
        15,
        INK,
        "middle",
    )
    by_color = {}
    for row, values in enumerate(evidence["pixel_gaps"]):
        for col, delta in enumerate(values):
            level = min(12, round(abs(delta) * 12 / 0.0005))
            c = mix("#f2f5f7", TEAL if delta >= 0 else RED, level / 12)
            by_color.setdefault(c, []).append(
                f"M{x0 + 8 * col} {424 + 8 * row}h8v8h-8Z"
            )
    for c, segments in by_color.items():
        svg.append(f'<path fill="{c}" d="{"".join(segments)}"/>')
    label(
        x0,
        655,
        f"{evidence['positive_pixels']} of 1,248 pixels favor the true column",
        15,
    )
label(36, 406, "Signed pixel contributions to the score gap", 17, INK, weight=700)
label(551, 405, "Blind", 14, RED, "end", 700)
for level in range(-12, 13):
    color = mix("#f2f5f7", TEAL if level >= 0 else RED, abs(level) / 12)
    svg.append(
        f'<rect x="{562 + 9 * (level + 12)}" y="393" width="9" height="13" fill="{color}"/>'
    )
label(799, 405, "True", 14, TEAL, weight=700)
label(857, 405, "±0.0005", 13)
svg.extend(["</g>", "</svg>"])
(HERE / "column_audit.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")
