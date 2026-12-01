"""Render Figure 1: Stockfish NNUE pipeline schematic and three concrete proxy failure boards."""

import csv
from pathlib import Path
from xml.etree import ElementTree as ET

import chess
import chess.svg

SVG = "http://www.w3.org/2000/svg"
X_LINK = "http://www.w3.org/1999/xlink"

NAVY = "#24587E"
TEAL = "#17776F"
RUST = "#AD502F"
INK = "#192E3A"
GRAY = "#5C6F7B"
PALE = "#EEF3F6"
BORDER = "#B9C7D0"

BOARD_COLORS = {
    "square light": "#f2ede3",
    "square dark": "#adbec5",
    "margin": "#ffffff",
    "outer border": "#ffffff00",
    "inner border": "#3a4c52",
    "coord": "#354950",
}


def load_witnesses(csv_path):
    with csv_path.open() as f:
        return {row["regime"]: row for row in csv.DictReader(f)}


def add_rect(parent, x, y, w, h, fill, stroke, rx=6, lw=1.2, dash=None):
    attrs = {
        "x": str(x),
        "y": str(y),
        "width": str(w),
        "height": str(h),
        "rx": str(rx),
        "fill": fill,
        "stroke": stroke,
        "stroke-width": str(lw),
    }
    if dash:
        attrs["stroke-dasharray"] = dash
    return ET.SubElement(parent, f"{{{SVG}}}rect", attrs)


def add_text(parent, x, y, text, size=9.5, weight="normal", fill=INK, anchor="start"):
    el = ET.SubElement(
        parent,
        f"{{{SVG}}}text",
        {
            "x": str(x),
            "y": str(y),
            "font-family": "DejaVu Sans, sans-serif",
            "font-size": str(size),
            "font-weight": weight,
            "fill": fill,
            "text-anchor": anchor,
        },
    )
    el.text = text
    return el


def add_arrow_line(parent, x1, y1, x2, y2, color=GRAY, lw=1.6):
    ET.SubElement(
        parent,
        f"{{{SVG}}}line",
        {
            "x1": str(x1),
            "y1": str(y1),
            "x2": str(x2 - 5),
            "y2": str(y2),
            "stroke": color,
            "stroke-width": str(lw),
        },
    )
    ET.SubElement(
        parent,
        f"{{{SVG}}}polygon",
        {
            "points": f"{x2},{y2} {x2 - 7},{y2 - 3.8} {x2 - 7},{y2 + 3.8}",
            "fill": color,
        },
    )


def build_board_svg(fen, arrows, fill):
    board = chess.Board(fen)
    svg_str = chess.svg.board(
        board,
        colors=BOARD_COLORS,
        fill=fill,
        arrows=arrows,
        borders=True,
        size=226,
    )
    el = ET.fromstring(svg_str)
    # Remove any embedded XML declarations / normalize attributes for nested embedding
    el.attrib["width"] = "226"
    el.attrib["height"] = "226"
    return el


def render(out_dir):
    witnesses = load_witnesses(out_dir / "results/unified-phantom-witnesses.csv")

    ET.register_namespace("", SVG)
    ET.register_namespace("xlink", X_LINK)
    root = ET.Element(
        f"{{{SVG}}}svg",
        {
            "viewBox": "0 0 780 512",
            "width": "780",
            "height": "512",
        },
    )
    add_rect(root, 0, 0, 780, 512, "#ffffff", "none", rx=0, lw=0)

    # Panel (a): Pipeline schematic
    add_text(root, 12, 20, "a   Stockfish NNUE evaluation pipeline and static proxy bottleneck", size=11.5, weight="bold")

    boxes = [
        (12, 34, 126, 108, PALE, BORDER, None, "Board state", [
            "White move i vs. j",
            "Enemy square y",
            "SF18: active threats",
            "(& occupied squares)",
        ]),
        (164, 34, 198, 108, "#EDF4F8", NAVY, None, "Feature Transformer", [
            "King-relative HalfKA (2×1024)",
            "ΔR = u(i) − u(j) cancels y",
            "ClippedReLU [0, 127] creates",
            "state-gated proxy differences",
        ]),
        (388, 34, 150, 108, PALE, BORDER, None, "Dense Hidden Head", [
            "H1 (8 units) → clip [0, 127]",
            "H2 (32 units) → clip [0, 127]",
            "Narrow tactical & broad",
            "exposure readouts",
        ]),
        (564, 34, 104, 108, PALE, BORDER, None, "Static Score", [
            "Positional head",
            "+ Direct PSQT",
            "No look-ahead",
            "beyond ply 0",
        ]),
        (692, 34, 78, 108, "#F8FAF9", TEAL, "4,3", "Search", [
            "Depth 1:",
            "1-ply traps",
            "Depth 2–8:",
            "races & pins",
        ]),
    ]
    for x, y, w, h, fill, stroke, dash, title, lines in boxes:
        add_rect(root, x, y, w, h, fill, stroke, rx=6, lw=1.25, dash=dash)
        add_text(root, x + w / 2, y + 19, title, size=9.6, weight="bold", fill=INK, anchor="middle")
        for idx, line in enumerate(lines):
            add_text(root, x + w / 2, y + 40 + idx * 16.5, line, size=8.1, fill=GRAY if idx > 0 or title != "Feature Transformer" else NAVY, anchor="middle")

    for x1, x2 in [(138, 164), (362, 388), (538, 564), (668, 692)]:
        add_arrow_line(root, x1, 88, x2, 88, color=NAVY if x1 < 600 else TEAL)

    # Bottom summary banner for panel a
    add_rect(root, 12, 150, 758, 26, "#F7EFEA", "#DFC2B5", rx=4, lw=0.9)
    add_text(
        root,
        391,
        166.5,
        "Key mechanism: raw move margins are additive across pieces until [0, 127] clipping; post-clipping proxies fail when an unmodeled reply overrides the local geometry.",
        size=8.3,
        fill=RUST,
        anchor="middle",
    )

    # Panels b, c, d: Three concrete witness boards
    cap = witnesses["capture_promotion_4p"]
    pin = witnesses["pinned_phantom_fork_4p"]
    cnt = witnesses["counter_promotion_5p"]

    panels = [
        (
            "b   Capture-promotion trap (KQvKP)",
            cap["parent_fen"],
            [
                chess.svg.Arrow(chess.E1, chess.E4, color=TEAL),
                chess.svg.Arrow(chess.E1, chess.F1, color=RUST),
                chess.svg.Arrow(chess.G2, chess.F1, color="#C97B63"),
            ],
            {chess.F1: "#AD502F35", chess.E4: "#17776F30"},
            [
                "Qf1 guards g1 but allows ...gxf1=Q#",
                f"SF14.1: Qf1={cap['sf141_h']} vs Qe4=+{cap['sf141_l']} (prefers Qf1)",
                "Outcome: Qf1 loses, Qe4 draws",
            ],
        ),
        (
            "c   Pinned phantom fork (KRvKN)",
            pin["parent_fen"],
            [
                chess.svg.Arrow(chess.A2, chess.A6, color=RUST),
                chess.svg.Arrow(chess.A2, chess.A3, color=TEAL),
            ],
            {chess.A3: "#17776F30", chess.C2: "#AD502F35", chess.E3: "#D4A35945"},
            [
                "Ra3 pins Ne3 to Kh3; c2 fork is illegal",
                f"SF14.1: Ra3={pin['sf141_l']} vs Ra6={pin['sf141_h']} (prefers Ra6)",
                f"SF18 Big: Ra3={pin['sf18_big_raw_l']} vs Ra6=+{pin['sf18_big_raw_h']} (rescued)",
            ],
        ),
        (
            "d   Counter-promotion race (KNPvKP)",
            cnt["parent_fen"],
            [
                chess.svg.Arrow(chess.F2, chess.H1, color=TEAL),
                chess.svg.Arrow(chess.G2, chess.H1, color="#C97B63"),
                chess.svg.Arrow(chess.E7, chess.E8, color="#499891"),
            ],
            {chess.H1: "#17776F30", chess.E8: "#17776F25", chess.D3: "#AD502F28"},
            [
                "Nh1 allows ...gxh1=Q, met by e8=Q draw",
                f"NoThreats: Nh1={cnt['sf18_nothreats_l']}, Nd3=+{cnt['sf18_nothreats_h']} (correct)",
                f"FullThreats: Nh1=+{cnt['sf18_big_raw_l']}, Nd3=+{cnt['sf18_big_raw_h']} (reversed)",
            ],
        ),
    ]

    for idx, (title, fen, arrows, fill, lines) in enumerate(panels):
        px = 12 + idx * 256
        py = 198
        add_text(root, px, py + 12, title, size=10.3, weight="bold")
        board_el = build_board_svg(fen, arrows, fill)
        board_el.attrib["x"] = str(px + 9)
        board_el.attrib["y"] = str(py + 21)
        root.append(board_el)
        for li, text in enumerate(lines):
            col = INK if li == 0 else GRAY
            add_text(root, px + 122, py + 266 + li * 14.5, text, size=8.0, fill=col, anchor="middle")

    ET.SubElement(
        root, f"{{{SVG}}}metadata"
    ).text = "Board artwork by Colin M. L. Burnett via python-chess."
    ET.indent(root)
    out_path = out_dir / "paper-overview.svg"
    out_path.write_text(ET.tostring(root, encoding="unicode") + "\n")
    print("Wrote", out_path)


if __name__ == "__main__":
    render(Path(__file__).resolve().parent)
