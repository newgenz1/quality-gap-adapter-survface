"""Create the paper's 1:1 quality-gap adapter pipeline schematic.

The PNG is rendered at 300 dpi for inclusion in the manuscript. The figure is
drawn from methods and feature definitions stated in DRAFT_PAPER_v2.8.md.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures" / "quality_gap_adapter_pipeline_v1.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

W, H = 2450, 1060
BG = "#FFFFFF"
NAVY = "#17365D"
INK = "#243746"
MUTED = "#526878"
TEAL = "#23869A"
LINE = "#AAB8C3"
PALE_BLUE = "#F1F6FB"
PALE_TEAL = "#EFF8F9"
PALE_GREEN = "#F0F7F2"
PALE_PURPLE = "#F5F2FA"
PALE_ORANGE = "#FFF7ED"
PALE_GRAY = "#F4F7FA"

FONT_DIR = Path(r"C:\Windows\Fonts")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    filename = "arialbd.ttf" if bold else "arial.ttf"
    return ImageFont.truetype(str(FONT_DIR / filename), size=size)


img = Image.new("RGB", (W, H), BG)
draw = ImageDraw.Draw(img)


def centered(text: str, xy: tuple[int, int], fnt, fill=INK) -> None:
    draw.text(xy, text, font=fnt, fill=fill, anchor="mm")


def card(x: int, fill: str, title: str) -> None:
    draw.rounded_rectangle((x, 205, x + 340, 755), radius=26, fill=fill, outline="#496273", width=3)
    centered(title, (x + 170, 250), font(31, True), NAVY)


def arrow(x1: int, x2: int, y: int = 485) -> None:
    draw.line((x1, y, x2 - 16, y), fill=TEAL, width=8)
    draw.polygon(((x2, y), (x2 - 22, y - 15), (x2 - 22, y + 15)), fill=TEAL)


def face_icon(cx: int, top: int, label: str) -> None:
    draw.rounded_rectangle((cx - 58, top, cx + 58, top + 165), radius=10, fill="#FFFFFF", outline=LINE, width=3)
    draw.ellipse((cx - 22, top + 30, cx + 22, top + 74), fill="#526878")
    draw.rounded_rectangle((cx - 42, top + 75, cx + 42, top + 143), radius=30, fill="#526878")
    centered(label, (cx, top + 190), font(23), MUTED)


title_font = font(48, True)
subtitle_font = font(28)
heading_font = font(25, True)
body_font = font(23)
small_font = font(20)
formula_font = font(29)

centered("Quality-Gap Score Adapter for 1:1 Face Verification", (W // 2, 65), title_font, NAVY)
centered("The adapter changes each pair's score; one calibrated threshold is fixed per operating target.",
         (W // 2, 122), subtitle_font, MUTED)

xs = [65, 460, 855, 1250, 1645, 2040]
fills = [PALE_BLUE, PALE_TEAL, PALE_GREEN, PALE_PURPLE, PALE_ORANGE, PALE_BLUE]
titles = ["Image pair", "Preprocessing", "Frozen backbone", "Pair features z", "Score adapter", "Decision"]
for x, fill, heading in zip(xs, fills, titles):
    card(x, fill, heading)
for left, right in zip(xs[:-1], xs[1:]):
    arrow(left + 340, right)

# 1. One reference/probe pair.
face_icon(xs[0] + 112, 330, "Reference")
face_icon(xs[0] + 228, 330, "Probe")
centered("one specified pair", (xs[0] + 170, 620), body_font)

# 2. Dataset-specific image preparation.
draw.rounded_rectangle((xs[1] + 28, 325, xs[1] + 312, 450), radius=15,
                       fill="#FFFFFF", outline="#8CA2AF", width=2)
centered("Detect + align", (xs[1] + 170, 362), body_font, NAVY)
centered("LFW / XQLFW", (xs[1] + 170, 410), small_font, MUTED)
draw.rounded_rectangle((xs[1] + 28, 478, xs[1] + 312, 603), radius=15,
                       fill="#FFFFFF", outline="#8CA2AF", width=2)
centered("Resize supplied crop", (xs[1] + 170, 515), body_font, NAVY)
centered("QMUL-SurvFace", (xs[1] + 170, 563), small_font, MUTED)

# 3. Frozen face representation model.
node_x = [xs[2] + 70, xs[2] + 170, xs[2] + 270]
node_y = [360, 415, 470, 525]
for yi in node_y:
    draw.ellipse((node_x[0] - 10, yi - 10, node_x[0] + 10, yi + 10), fill="#FFFFFF", outline=TEAL, width=3)
    draw.ellipse((node_x[1] - 10, yi - 10, node_x[1] + 10, yi + 10), fill="#FFFFFF", outline=TEAL, width=3)
    draw.ellipse((node_x[2] - 10, yi - 10, node_x[2] + 10, yi + 10), fill="#FFFFFF", outline=TEAL, width=3)
for y1 in node_y:
    for y2 in node_y:
        draw.line((node_x[0] + 10, y1, node_x[1] - 10, y2), fill="#91A8B4", width=2)
        draw.line((node_x[1] + 10, y1, node_x[2] - 10, y2), fill="#91A8B4", width=2)
centered("buffalo_l ResNet-50", (xs[2] + 170, 605), body_font, NAVY)
centered("512-D normalized embeddings", (xs[2] + 170, 648), small_font, MUTED)
centered("weights frozen", (xs[2] + 170, 690), small_font, MUTED)

# 4. The matched 12-feature baseline and the 3 added quality-gap inputs.
feature_rows = [
    ("7", "cosine + embedding statistics"),
    ("5", "quality means + blur interactions"),
    ("3", ("absolute quality gaps", "blur / brightness / contrast")),
]
row_y = [352, 438, 524]
for (count, label), y in zip(feature_rows, row_y):
    draw.rounded_rectangle((xs[3] + 20, y - 28, xs[3] + 320, y + 28), radius=14,
                           fill="#FFFFFF", outline="#A49AB9", width=2)
    draw.ellipse((xs[3] + 29, y - 19, xs[3] + 65, y + 19), fill="#DCE8F1")
    centered(count, (xs[3] + 47, y), font(20, True), NAVY)
    if isinstance(label, tuple):
        centered(label[0], (xs[3] + 195, y - 10), font(17), INK)
        centered(label[1], (xs[3] + 195, y + 12), font(16), INK)
    else:
        centered(label, (xs[3] + 190, y), font(18), INK)
draw.rounded_rectangle((xs[3] + 29, 590, xs[3] + 311, 633), radius=12, fill=NAVY)
centered("15-feature adapter", (xs[3] + 170, 611), font(20, True), "#FFFFFF")
centered("12-feature comparator omits the 3 gaps", (xs[3] + 170, 680), font(17), MUTED)

# 5. Logistic pair-score mapping.
draw.line((xs[4] + 54, 530, xs[4] + 292, 530), fill=LINE, width=3)
draw.line((xs[4] + 65, 545, xs[4] + 65, 340), fill=LINE, width=3)
draw.line((xs[4] + 72, 506, xs[4] + 111, 500, xs[4] + 138, 480,
           xs[4] + 159, 434, xs[4] + 180, 390, xs[4] + 210, 372,
           xs[4] + 246, 367, xs[4] + 286, 367), fill=TEAL, width=7, joint="curve")
centered("logistic regression", (xs[4] + 170, 586), body_font, NAVY)
centered("p_same = sigmoid(w^T z_tilde + b)", (xs[4] + 170, 634), small_font, INK)
centered("pair-dependent score", (xs[4] + 170, 682), small_font, MUTED)

# 6. Fixed operating point, then one binary output.
draw.rounded_rectangle((xs[5] + 26, 322, xs[5] + 314, 394), radius=15,
                       fill="#FFFFFF", outline="#8CA2AF", width=2)
centered("tau: calibrated per target", (xs[5] + 170, 346), small_font, NAVY)
centered("then frozen", (xs[5] + 170, 375), small_font, MUTED)
centered("p_same >= tau ?", (xs[5] + 170, 452), heading_font, INK)
draw.line((xs[5] + 170, 478, xs[5] + 170, 512), fill=TEAL, width=4)
draw.line((xs[5] + 54, 512, xs[5] + 286, 512), fill=TEAL, width=4)
draw.line((xs[5] + 54, 512, xs[5] + 54, 534), fill=TEAL, width=4)
draw.line((xs[5] + 286, 512, xs[5] + 286, 534), fill=TEAL, width=4)
draw.rounded_rectangle((xs[5] + 20, 534, xs[5] + 158, 598), radius=13,
                       fill="#EAF4EE", outline="#629477", width=2)
draw.rounded_rectangle((xs[5] + 182, 534, xs[5] + 320, 598), radius=13,
                       fill="#F8EEEE", outline="#AE7777", width=2)
centered("SAME", (xs[5] + 89, 566), font(20, True), "#315F43")
centered("DIFFERENT", (xs[5] + 251, 566), font(18, True), "#7B4141")
centered("one decision per pair", (xs[5] + 170, 666), small_font, MUTED)

# Compact equation and experimental rule.
draw.rounded_rectangle((65, 810, 2380, 1025), radius=23, fill=PALE_GRAY, outline=LINE, width=2)
centered("PAIR-SCORE AND DECISION", (W // 2, 846), font(22, True), NAVY)
centered("p_same = sigmoid(w^T z_tilde + b)     y_hat = 1[p_same >= tau]",
         (W // 2, 894), formula_font, INK)
centered("For each target, tau is selected on disjoint development identities and held fixed for evaluation.",
         (W // 2, 945), body_font, MUTED)
centered("The 12-feature comparator uses the same backbone and omits the three absolute quality gaps.",
         (W // 2, 986), body_font, MUTED)

img.save(OUT, dpi=(300, 300), optimize=True)
print(OUT)
