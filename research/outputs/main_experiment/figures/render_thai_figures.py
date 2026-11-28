# -*- coding: utf-8 -*-
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

OUT = Path(__file__).resolve().parent
FONT = Path(r"C:/Windows/Fonts/tahoma.ttf")
FONT_BOLD = Path(r"C:/Windows/Fonts/tahomabd.ttf")


def f(size, bold=False):
    return ImageFont.truetype(str(FONT_BOLD if bold and FONT_BOLD.exists() else FONT), size)


BG = "#f7f8fa"
PANEL = "#ffffff"
TEXT = "#1d2733"
MUTED = "#667386"
LINE = "#cfd8e5"
BLUE = "#2457c5"
BLUE_BG = "#eef4ff"
GREEN_BG = "#eefaf2"
GREEN = "#7ac79b"
YELLOW_BG = "#fff4d6"
YELLOW = "#d0a22e"
CODE = "#33415c"
ARROW = "#6b7789"


def arrow(d, start, end, fill=ARROW, width=4):
    x1, y1 = start
    x2, y2 = end
    d.line((x1, y1, x2, y2), fill=fill, width=width)
    angle = math.atan2(y2 - y1, x2 - x1)
    size = 16
    points = [
        (x2, y2),
        (x2 - size * math.cos(angle - math.pi / 6), y2 - size * math.sin(angle - math.pi / 6)),
        (x2 - size * math.cos(angle + math.pi / 6), y2 - size * math.sin(angle + math.pi / 6)),
    ]
    d.polygon(points, fill=fill)


def box(d, x, y, w, h, title, lines, step="", cmd="", fill=PANEL, outline=LINE):
    d.rounded_rectangle((x, y, x + w, y + h), radius=18, fill=fill, outline=outline, width=3)
    if step:
        d.text((x + 24, y + 20), step, font=f(16, True), fill=BLUE)
    d.text((x + 24, y + 55), title, font=f(22, True), fill=TEXT)
    yy = y + 88
    for line in lines:
        d.text((x + 24, yy), line, font=f(16), fill="#4e5c6f")
        yy += 24
    if cmd:
        d.text((x + 24, y + h - 30), cmd, font=f(14), fill=CODE)


def figure_1():
    im = Image.new("RGB", (1600, 900), BG)
    d = ImageDraw.Draw(im)
    d.text((70, 50), "รูปที่ 1 กระบวนการทดลองสำหรับการยืนยันใบหน้าแบบ 1:1", font=f(34, True), fill=TEXT)
    d.text((70, 92), "LFW → แบ่ง dev/test ไม่ซ้ำบุคคล → calibrate บน dev → lock → evaluate บน test", font=f(20), fill=MUTED)

    d.rounded_rectangle((50, 135, 1550, 435), radius=22, outline="#d8dee8", width=2)
    d.text((75, 150), "เตรียมข้อมูลและสร้างคะแนน", font=f(18, True), fill=MUTED)
    top = [
        (90, 205, 210, 140, "LFW Dataset", ["ตรวจจำนวนภาพ", "และ identity"], "STEP 1", ""),
        (360, 205, 210, 140, "Split", ["แบ่ง dev/test แบบ", "identity-disjoint"], "STEP 2", ""),
        (630, 205, 210, 140, "Pairs", ["สร้าง genuine", "และ impostor"], "STEP 3", ""),
        (900, 205, 230, 140, "Probe Degrade", ["clean / low-resolution", "ก่อน detection"], "STEP 4", ""),
        (1190, 205, 250, 140, "Embedding + Scores", ["detect → align → embed", "คำนวณ similarity"], "STEP 5", ""),
    ]
    for item in top:
        box(d, *item)
    for a, b in [((300, 275), (350, 275)), ((570, 275), (620, 275)), ((840, 275), (890, 275)), ((1130, 275), (1180, 275))]:
        arrow(d, a, b)

    d.rounded_rectangle((50, 485, 1550, 785), radius=22, outline="#d8dee8", width=2)
    d.text((75, 500), "ปรับ threshold และวัดผล", font=f(18, True), fill=MUTED)
    bottom = [
        (90, 555, 250, 145, "Calibrate on Dev", ["global / quality / oracle"], "STEP 6", "", BLUE_BG, "#7ea0e6"),
        (410, 555, 220, 145, "Experiment Lock", ["freeze artefacts", "ก่อนเปิดผล test"], "STEP 7", "", YELLOW_BG, YELLOW),
        (700, 555, 220, 145, "Evaluate Test", ["FMR, FNMR, TAR"], "STEP 8", "", GREEN_BG, GREEN),
        (990, 555, 220, 145, "Bootstrap", ["identity-aware CI"], "STEP 9", "", PANEL, LINE),
        (1280, 555, 220, 145, "Report", ["ผลหลัก + CI", "ตรวจย้อนหลังได้"], "STEP 10", "", PANEL, LINE),
    ]
    for item in bottom:
        box(d, *item)
    for a, b in [((340, 627), (400, 627)), ((630, 627), (690, 627)), ((920, 627), (980, 627)), ((1210, 627), (1270, 627))]:
        arrow(d, a, b)
    d.line((1315, 345, 1315, 420, 215, 455, 215, 545), fill=ARROW, width=4)
    arrow(d, (215, 520), (215, 545))
    d.text((70, 835), "หลักการสำคัญ: เลือก threshold จาก development set เท่านั้น และรายงานผล test หลัง verify experiment lock แล้ว", font=f(20), fill=MUTED)
    im.save(OUT / "figure-1-experiment-workflow.png", quality=95)


def group(d, x, y, w, h, header, files, notes, fill=PANEL, outline=LINE):
    d.rounded_rectangle((x, y, x + w, y + h), radius=18, fill=fill, outline=outline, width=3)
    d.text((x + 30, y + 28), header, font=f(24, True), fill=TEXT)
    yy = y + 72
    for file in files:
        d.text((x + 30, yy), file, font=f(17, True), fill="#1f355d")
        yy += 30
    yy += 5
    for note in notes:
        d.text((x + 30, yy), note, font=f(16), fill="#4e5c6f")
        yy += 27


def figure_2():
    im = Image.new("RGB", (1600, 1000), BG)
    d = ImageDraw.Draw(im)
    d.text((70, 50), "รูปที่ 2 รายงานผลการทดลองและไฟล์ artefacts ที่ใช้ตรวจสอบย้อนกลับ", font=f(34, True), fill=TEXT)
    d.text((70, 92), "เริ่มอ่านจากผลหลัก แล้วไล่ย้อนกลับไป protocol, score, threshold และ experiment lock", font=f(20), fill=MUTED)

    group(d, 90, 165, 410, 215, "ผลลัพธ์หลัก", ["test_metrics.csv"], ["ตาราง FMR / FNMR / TAR บน test set", "กรอง POOLED และ end_to_end เพื่อรายงานผลหลัก"], BLUE_BG, "#7ea0e6")
    group(d, 595, 165, 410, 215, "สถิติและความเชื่อมั่น", ["statistical_summary.csv"], ["Bootstrap 95% CI และ delta", "ใช้ดูว่า quality-conditioned ต่างจาก global หรือไม่"], GREEN_BG, GREEN)
    group(d, 1100, 165, 410, 215, "ตรวจรายคู่ภาพ", ["test_decisions.csv"], ["ผล accept/reject ราย pair", "มี score, threshold และ quality bin ที่ใช้จริง"])
    group(d, 90, 455, 410, 215, "Protocol", ["split_manifest.json", "pair_protocol_manifest.json"], ["ยืนยัน identity-disjoint split และ pair counts", "ใช้เขียนวิธีวิจัยเรื่องการกัน leakage"])
    group(d, 595, 455, 410, 215, "Scores และ Features", ["dev_scores.csv / test_scores.csv", "*_image_features.csv"], ["คะแนน similarity และผล detect/embed รายภาพ", "ห้ามใช้ test_scores เพื่อเลือก threshold"])
    group(d, 1100, 455, 410, 215, "Calibration", ["global_thresholds.json", "quality_conditioned_thresholds.json", "oracle_thresholds.json"], ["threshold ที่เลือกจาก dev เท่านั้น"])
    group(d, 340, 745, 410, 170, "Experiment Lock", ["experiment_lock.json"], ["SHA-256 ของ artefacts สำคัญ 10 ไฟล์", "ต้อง verify ก่อน evaluate-test"], YELLOW_BG, YELLOW)
    group(d, 850, 745, 410, 170, "Validation", ["research.experiment validate"], ["artefacts_missing = []", "lock verified, tests passed 147"])

    for a, b in [((500, 270), (585, 270)), ((1005, 270), (1090, 270)), ((295, 380), (295, 445)), ((800, 380), (800, 445)), ((1305, 380), (1305, 445)), ((500, 560), (585, 560)), ((1005, 560), (1090, 560)), ((750, 830), (840, 830))]:
        arrow(d, a, b)
    d.text((70, 955), "หลักในการอ่าน: ผลหลักอยู่ที่ test_metrics.csv; ความน่าเชื่อถือดูที่ statistical_summary.csv; การทำซ้ำและกัน leakage ดูจาก manifest และ lock", font=f(20), fill=MUTED)
    im.save(OUT / "figure-2-artefact-map.png", quality=95)


if __name__ == "__main__":
    figure_1()
    figure_2()
    print("rendered Thai PNG figures")
