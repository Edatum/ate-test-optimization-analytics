import os, json
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
base_dir = BASE_DIR
charts_dir = os.path.join(base_dir, "charts")
out_pptx = os.path.join(base_dir, "Qualcomm_SoC_ATE_Test_Optimization_Eduardo_Santos.pptx")

with open(os.path.join(base_dir, "metrics_summary.json")) as f:
    M = json.load(f)

audit = M["audit"]
models = M["model_results"]
trunc = M["truncation"]
pols = M["adaptive_policies"]
pol_by_pct = {p["prefix_pct"]: p for p in pols}

def pol_row(label, pct):
    p = pol_by_pct[pct]
    return [
        label,
        f"{p['time_saved_pct']:.2f}%",
        f"{p['recall'] * 100:.2f}%",
        f"{p['recall_wilson_95_low_pct']:.2f}-{p['recall_wilson_95_high_pct']:.2f}",
        str(p["fn"]),
    ]
stress = M["stress_tests"]
econ = M["ate_economics_illustrative"]

# Fresh 16:9 widescreen presentation (zero external template)
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
prs.core_properties.author = "Eduardo Santos Flores"
prs.core_properties.title = "Post-Silicon ATE Test Time Optimization and Process Drift Analytics"
prs.core_properties.subject = "Semiconductor Analytics Portfolio"
prs.core_properties.comments = "EdoAnalytics Semiconductor Analytics Portfolio"

blank_layout = prs.slide_layouts[6]

# Strict BI Contraste Gris blue-only palette (zero red, amber, or green)
BG_GRAY = RGBColor(0xE9, 0xED, 0xF0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT_BLUE = RGBColor(0xE6, 0xF2, 0xFB)
INSET_BG = RGBColor(0xF4, 0xF7, 0xFA)
BORDER = RGBColor(0xD1, 0xDC, 0xE3)
NAVY = RGBColor(0x0F, 0x29, 0x44)
BLUE = RGBColor(0x00, 0x78, 0xD4)
MID_BLUE = RGBColor(0x00, 0x5A, 0x9E)
CYAN = RGBColor(0x3B, 0xBB, 0xD0)
SLATE = RGBColor(0x4B, 0x60, 0x70)
WM_GRAY = RGBColor(0x6B, 0x7C, 0x93)
DARK_TXT = RGBColor(0x1E, 0x29, 0x3B)

FONT_SANS = "DejaVu Sans"
FONT_MONO = "DejaVu Sans Mono"

def new_slide():
    slide = prs.slides.add_slide(blank_layout)
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = BG_GRAY
    return slide

def add_rect(slide, x, y, w, h, fill_rgb=WHITE, border_rgb=BORDER, border_pt=0.75, rounded=False):
    stype = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(stype, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_rgb
    if border_rgb is not None:
        sh.line.color.rgb = border_rgb
        sh.line.width = Pt(border_pt)
    else:
        sh.line.fill.background()
    if rounded:
        try:
            sh.adjustments[0] = 0.04
        except Exception:
            pass
    return sh

def add_textbox(slide, x, y, w, h, text, size=10.5, bold=False, color=DARK_TXT, font=FONT_SANS, align=PP_ALIGN.LEFT, line_spacing=1.18):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    r = p.add_run()
    r.text = text
    r.font.name = font
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb

def add_bullets(slide, x, y, w, h, items, size=9.8, color=DARK_TXT, space_after=6):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.16
        if isinstance(item, tuple):
            lead, body = item
            r0 = p.add_run()
            r0.text = "▪  " + lead + " "
            r0.font.name = FONT_SANS
            r0.font.size = Pt(size)
            r0.font.bold = True
            r0.font.color.rgb = NAVY
            r1 = p.add_run()
            r1.text = body
            r1.font.name = FONT_SANS
            r1.font.size = Pt(size)
            r1.font.color.rgb = color
        else:
            r0 = p.add_run()
            r0.text = "▪  " + item
            r0.font.name = FONT_SANS
            r0.font.size = Pt(size)
            r0.font.color.rgb = color
    return tb

def add_header(slide, kicker, title, slide_num, total_slides=9):
    add_rect(slide, 0, 0, 13.333, 0.08, fill_rgb=BLUE, border_rgb=None)
    add_textbox(slide, 0.55, 0.20, 9.5, 0.26, kicker.upper(), size=8.5, bold=True, color=MID_BLUE, font=FONT_MONO)
    # Subtle EdoAnalytics brand watermark top-right on every slide
    add_textbox(slide, 10.65, 0.20, 2.13, 0.26, "EdoAnalytics", size=9.2, bold=True, color=WM_GRAY, font=FONT_MONO, align=PP_ALIGN.RIGHT)
    add_textbox(slide, 0.55, 0.48, 12.2, 0.52, title, size=18.5, bold=True, color=NAVY, font=FONT_SANS)
    add_rect(slide, 0.55, 7.06, 12.23, 0.012, fill_rgb=BORDER, border_rgb=None)
    add_textbox(slide, 0.55, 7.12, 9.8, 0.25, "Eduardo Santos Flores  |  EdoAnalytics  |  Post-Silicon ATE Test Time Optimization  |  Source: UCR Wafer (Olszewski, 2001)", size=7.5, color=SLATE, font=FONT_MONO)
    add_textbox(slide, 11.55, 7.12, 1.23, 0.25, f"{slide_num:02d} / {total_slides:02d}", size=8.2, bold=True, color=MID_BLUE, font=FONT_MONO, align=PP_ALIGN.RIGHT)

def add_table(slide, x, y, w, h, headers, rows, col_widths=None, font_size=8.8):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)
    for c_idx, h_txt in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_txt
        r.font.name = FONT_SANS
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE
    for r_idx, row in enumerate(rows):
        bg_c = WHITE if r_idx % 2 == 0 else INSET_BG
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_c
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_SANS
            r.font.size = Pt(font_size)
            r.font.bold = (c_idx == 0)
            r.font.color.rgb = NAVY if c_idx == 0 else DARK_TXT
    return tbl_shape

# ================= SLIDE 1: COVER =================
s1 = new_slide()
add_rect(s1, 0, 0, 13.333, 0.14, fill_rgb=NAVY, border_rgb=None)
add_rect(s1, 0, 0.14, 13.333, 0.05, fill_rgb=BLUE, border_rgb=None)
add_rect(s1, 0.65, 0.72, 12.03, 5.95, fill_rgb=WHITE, border_rgb=BORDER, border_pt=1.0, rounded=True)
add_rect(s1, 0.65, 0.72, 0.14, 5.95, fill_rgb=BLUE, border_rgb=None)

add_textbox(s1, 1.15, 1.08, 8.2, 0.30, "EDOANALYTICS  |  SEMICONDUCTOR ANALYTICS PORTFOLIO", size=9.5, bold=True, color=MID_BLUE, font=FONT_MONO)
add_textbox(s1, 10.10, 1.08, 2.20, 0.30, "EdoAnalytics", size=10.0, bold=True, color=WM_GRAY, font=FONT_MONO, align=PP_ALIGN.RIGHT)
add_textbox(s1, 1.15, 1.52, 10.9, 1.45, "Post-Silicon ATE Test Time Optimization\nand Process Drift Analytics", size=31, bold=True, color=NAVY, font=FONT_SANS, line_spacing=1.10)
add_textbox(s1, 1.15, 3.12, 10.5, 0.95, "UCR Wafer contains inline wafer-processing sensor measurements from one sensor and one tool (data/Wafer.txt). This deck uses those 7,164 traces as a public time-series analogue for a multi-step post-silicon ATE sequence.", size=13.0, color=SLATE, font=FONT_SANS, line_spacing=1.22)

pills = [
    ("7,164 WAVEFORMS", "152 sequential sensor steps"),
    ("56.0% TIME CUT", "Balanced two-stage early exit"),
    ("0.9996 ROC-AUC", "Random Forest on 6,164 holdout"),
    ("USD 1.34M / YR", "Illustrative ATE scale, 10M dies"),
]
for i, (ptop, pbot) in enumerate(pills):
    px = 1.15 + i * 2.78
    add_rect(s1, px, 4.30, 2.58, 0.94, fill_rgb=SOFT_BLUE, border_rgb=BORDER, border_pt=0.75, rounded=True)
    add_textbox(s1, px + 0.14, 4.42, 2.30, 0.32, ptop, size=9.8, bold=True, color=MID_BLUE, font=FONT_MONO)
    add_textbox(s1, px + 0.14, 4.78, 2.30, 0.38, pbot, size=9.2, color=NAVY, font=FONT_SANS)

add_rect(s1, 1.15, 5.58, 10.9, 0.015, fill_rgb=BORDER, border_rgb=None)
add_textbox(s1, 1.15, 5.74, 7.6, 0.58, "Eduardo Santos Flores\nEdoAnalytics  |  Semiconductor Analytics Portfolio", size=10.8, bold=True, color=NAVY, font=FONT_SANS)
add_textbox(s1, 8.85, 5.74, 3.2, 0.58, "Python  |  Scikit-Learn  |  BI Deck\nDecember 2026", size=9.2, color=SLATE, font=FONT_MONO, align=PP_ALIGN.RIGHT)

# ================= SLIDE 2: EXECUTIVE SUMMARY =================
s2 = new_slide()
add_header(s2, "01  Executive Summary", "Adaptive early-exit cuts ATE test time by 56.0% with no loss in defect recall", 2)

kpis = [
    ("56.03%", "Avg Sequence Time Saved", "Balanced 40% prefix policy stops clear normal and clear abnormal traces early at step 61."),
    ("96.69%", "Abnormal Trace Recall", "Matches the full 152-step Random Forest recall on 6,164 unseen test waveforms."),
    ("0.38%", "False Alarm Rate", "Only 21 normal traces out of 5,499 flagged falsely under the Balanced policy."),
    ("USD 1.34M", "Illustrative Annual Impact", "ATE scaling scenario per 10M SoC dies at 4 sec baseline and USD 0.06/sec, assuming time scales with measured steps."),
]
for i, (kval, ktitle, kdesc) in enumerate(kpis):
    kx = 0.55 + i * 3.10
    add_rect(s2, kx, 1.22, 2.92, 2.12, fill_rgb=WHITE, border_rgb=BORDER, rounded=True)
    add_rect(s2, kx, 1.22, 2.92, 0.08, fill_rgb=BLUE if i % 2 == 0 else NAVY, border_rgb=None)
    add_textbox(s2, kx + 0.16, 1.44, 2.60, 0.55, kval, size=24, bold=True, color=NAVY, font=FONT_MONO)
    add_textbox(s2, kx + 0.16, 2.02, 2.60, 0.30, ktitle, size=10.5, bold=True, color=MID_BLUE, font=FONT_SANS)
    add_textbox(s2, kx + 0.16, 2.34, 2.60, 0.90, kdesc, size=8.8, color=SLATE, font=FONT_SANS, line_spacing=1.18)

add_rect(s2, 0.55, 3.58, 12.23, 3.25, fill_rgb=WHITE, border_rgb=BORDER, rounded=True)
add_rect(s2, 0.55, 3.58, 0.10, 3.25, fill_rgb=NAVY, border_rgb=None)
add_textbox(s2, 0.85, 3.76, 11.6, 0.32, "WHAT I TESTED AND WHAT THE DATA SHOWS", size=9.5, bold=True, color=MID_BLUE, font=FONT_MONO)
add_bullets(s2, 0.85, 4.14, 11.6, 2.55, [
    ("Early sensor divergence makes a full sequence redundant for most traces.", "Across 7,164 UCR Wafer waveforms, normal and abnormal traces separate most strongly at step t8 with a KS score of 0.6549, while steps t60 to t89 form a flat low-signal plateau."),
    ("Two-stage adaptive screening beats static truncation.", "Under the Balanced 40% prefix policy, 84.38% of traces pass early, 9.21% fail early, and only 6.41% uncertain traces run the full 152-step sequence, keeping 96.69% recall and 0.9676 F1."),
    ("Isolation Forest finds the labeled faults without using labels.", "Trained only on 903 normal waveforms, it reached 0.9971 ROC-AUC, 100% recall, and a 7.07% false-alarm rate (389 normal traces flagged). Catching novel unseen drift is a pilot hypothesis."),
    ("Economics are transparent and clearly separated from dataset facts.", "The USD 1.34M figure is an illustrative ATE scaling scenario per 10M SoC dies. It assumes test time scales proportionally with measured waveform steps."),
], size=10.0, space_after=8)

# ================= SLIDE 3: DATA RADIOGRAPHY & AUDIT =================
s3 = new_slide()
add_header(s3, "02  Data Radiography and Quality Audit", "Clean 7,164-waveform semiconductor dataset with verified labels and low drift", 3)

add_rect(s3, 0.55, 1.18, 7.15, 5.65, fill_rgb=WHITE, border_rgb=BORDER, rounded=True)
add_textbox(s3, 0.78, 1.36, 6.7, 0.30, "DATASET PROFILE AND QUALITY CHECKS (UCR WAFER)", size=9.2, bold=True, color=MID_BLUE, font=FONT_MONO)
add_table(s3, 0.78, 1.74, 6.68, 4.82,
    ["Audit Check", "Train Split", "Holdout Test", "Audit Status"],
    [
        ["Total waveforms", "1,000", "6,164", "7,164 total"],
        ["Sequence length", "152 steps", "152 steps", "Uniform length"],
        ["Abnormal class (-1)", "97 (9.70%)", "665 (10.79%)", "10.64% overall"],
        ["Normal class (+1)", "903 (90.30%)", "5,499 (89.21%)", "Imbalanced"],
        ["Missing or Inf values", "0", "0", "Pass"],
        ["Exact duplicate rows", "0", "0", "Pass (7,164 unique)"],
        ["Sensor value range", "-3.05 to 11.79", "-2.98 to 12.13", "821 extreme (>5)"],
        ["Train-test drift (KS)", "Median 0.0425", "Max 0.0629", "Low drift"],
    ], col_widths=[2.20, 1.45, 1.50, 1.53], font_size=8.6)

add_rect(s3, 7.95, 1.18, 4.83, 5.65, fill_rgb=WHITE, border_rgb=BORDER, rounded=True)
add_rect(s3, 7.95, 1.18, 4.83, 0.08, fill_rgb=BLUE, border_rgb=None)
add_textbox(s3, 8.18, 1.40, 4.4, 0.30, "KEY AUDIT FINDINGS", size=9.2, bold=True, color=MID_BLUE, font=FONT_MONO)
add_bullets(s3, 8.18, 1.78, 4.4, 4.85, [
    ("Caught a metadata discrepancy.", "The bundled Wafer.txt note says 10.7% abnormal in train and 12.1% in test, although my direct count verified 9.70% in train and 10.79% in test. Every result uses the verified counts."),
    ("Large untouched holdout split.", "Because 86.0% of all waveforms sit in the 6,164-row test file, out-of-sample evaluation is strict and honest. I fit all scalers and models only on the 1,000 train rows."),
    ("Extreme traces kept in the sample.", "821 traces have at least one reading with |value| > 5. Among those traces, 7.31% are abnormal, versus 11.07% among the remaining 6,343 traces. Extreme magnitude is not a reliable fault marker here, so the traces stayed in the analysis."),
    ("Stable train-to-test baseline.", "Only 4 of 152 steps had a KS p-value below 0.01 between train and test, confirming that train and test share the same baseline process."),
], size=9.4, space_after=9)

# ================= SLIDE 4: WAVEFORM PROFILES =================
s4 = new_slide()
add_header(s4, "03  Early Signal Discovery", "Abnormal sensor traces diverge inside the first 40% of the test sequence", 4)

add_rect(s4, 0.55, 1.18, 8.15, 5.65, fill_rgb=WHITE, border_rgb=BORDER, rounded=True)
s4.shapes.add_picture(os.path.join(charts_dir, "chart1_waveform_profiles.png"), Inches(0.68), Inches(1.36), width=Inches(7.88))

add_rect(s4, 8.92, 1.18, 3.86, 5.65, fill_rgb=WHITE, border_rgb=BORDER, rounded=True)
add_rect(s4, 8.92, 1.18, 3.86, 0.08, fill_rgb=NAVY, border_rgb=None)
add_textbox(s4, 9.14, 1.40, 3.45, 0.30, "WHY EARLY EXIT WORKS", size=9.2, bold=True, color=MID_BLUE, font=FONT_MONO)
add_bullets(s4, 9.14, 1.78, 3.45, 4.85, [
    ("Strong early ramp divergence.", "Abnormal waveforms jump earlier around steps t8 to t38. Peak class separation happens at step t8 with KS = 0.6549."),
    ("Middle plateau adds little signal.", "Between steps t60 and t89 both classes flatten near +0.55, dropping mean KS separation to 0.2521."),
    ("Late tail catches edge cases.", "Steps t120 to t151 regain a 0.5263 mean KS as abnormal traces drop off earlier, which is why uncertain traces still escalate to the full sequence."),
    ("Zero leakage in window choice.", "I computed all KS separation curves strictly on the 1,000 training waveforms before touching the 6,164 holdout test set."),
], size=9.3, space_after=9)

# ================= SLIDE 5: MODEL COMPARISON =================
s5 = new_slide()
add_header(s5, "04  Supervised vs Unsupervised Models", "Random Forest leads labeled screening; Isolation Forest recovers labeled faults without labels", 5)

add_rect(s5, 0.55, 1.18, 8.05, 5.65, fill_rgb=WHITE, border_rgb=BORDER, rounded=True)
s5.shapes.add_picture(os.path.join(charts_dir, "chart4_model_comparison.png"), Inches(0.68), Inches(1.42), width=Inches(7.78))

add_rect(s5, 8.82, 1.18, 3.96, 5.65, fill_rgb=WHITE, border_rgb=BORDER, rounded=True)
add_rect(s5, 8.82, 1.18, 3.96, 0.08, fill_rgb=BLUE, border_rgb=None)
add_textbox(s5, 9.04, 1.40, 3.55, 0.30, "HOLDOUT MODEL VERDICT", size=9.2, bold=True, color=MID_BLUE, font=FONT_MONO)
add_bullets(s5, 9.04, 1.78, 3.55, 4.85, [
    ("Random Forest won cleanly.", "On 6,164 unseen waveforms it reached 0.9996 ROC-AUC, 0.9964 PR-AUC, 96.69% recall, and 0.36% false alarm rate."),
    ("HistGradientBoosting was close.", "It hit 0.9992 ROC-AUC and 0.9942 PR-AUC with 0.24% FPR, although default recall was lower at 92.78%."),
    ("Linear separation lagged.", "Logistic Regression dropped to 0.8703 PR-AUC and 84.21% recall because phase shifts in wafer traces are non-linear."),
    ("Label-free detector finds labeled faults.", "Isolation Forest trained only on 903 normal waveforms achieved 0.9971 ROC-AUC and 100% recall, with a 7.07% false-alarm rate (389 normal traces flagged). Novel drift detection remains a pilot hypothesis."),
], size=9.2, space_after=8)

# ================= SLIDE 6: TRUNCATION STUDY =================
s6 = new_slide()
add_header(s6, "05  Test-Time Truncation Study", "Measuring only 40% of steps preserves 0.9991 ROC-AUC and 0.9922 PR-AUC", 6)

add_rect(s6, 0.55, 1.18, 8.05, 5.65, fill_rgb=WHITE, border_rgb=BORDER, rounded=True)
s6.shapes.add_picture(os.path.join(charts_dir, "chart2_truncation_tradeoff.png"), Inches(0.68), Inches(1.42), width=Inches(7.78))

add_rect(s6, 8.82, 1.18, 3.96, 5.65, fill_rgb=WHITE, border_rgb=BORDER, rounded=True)
add_rect(s6, 8.82, 1.18, 3.96, 0.08, fill_rgb=NAVY, border_rgb=None)
add_textbox(s6, 9.04, 1.40, 3.55, 0.30, "PREFIX BENCHMARK NUMBERS", size=9.2, bold=True, color=MID_BLUE, font=FONT_MONO)
add_table(s6, 9.00, 1.78, 3.60, 2.55,
    ["Prefix", "Steps", "ROC-AUC", "PR-AUC", "Recall"],
    [
        ["20%", "30", "0.9979", "0.9845", "94.3%"],
        ["30%", "46", "0.9991", "0.9927", "95.9%"],
        ["40%", "61", "0.9991", "0.9922", "95.8%"],
        ["50%", "76", "0.9991", "0.9924", "95.3%"],
        ["100%", "152", "0.9996", "0.9964", "96.7%"],
    ], col_widths=[0.66, 0.62, 0.80, 0.80, 0.72], font_size=8.0)
add_bullets(s6, 9.04, 4.52, 3.55, 2.15, [
    ("Diminishing returns past 40%.", "Going from 40% to 100% of steps adds 60% more tester time for only +0.0005 ROC-AUC and +0.0042 PR-AUC."),
    ("Why not stop every trace at 40%?", "Static truncation alone lets 28 abnormal traces escape versus 22 on the full sequence, so I built a two-stage adaptive policy to recover that recall."),
], size=8.9, space_after=7)

# ================= SLIDE 7: ADAPTIVE EARLY-EXIT POLICY =================
s7 = new_slide()
add_header(s7, "06  Two-Stage Adaptive Early-Exit Policy", "Escalating 6.4% of uncertain traces keeps 96.69% recall and saves 56.0% time", 7)

add_rect(s7, 0.55, 1.18, 7.55, 5.65, fill_rgb=WHITE, border_rgb=BORDER, rounded=True)
s7.shapes.add_picture(os.path.join(charts_dir, "chart3_adaptive_early_exit.png"), Inches(0.66), Inches(1.45), width=Inches(7.32))

add_rect(s7, 8.32, 1.18, 4.46, 5.65, fill_rgb=WHITE, border_rgb=BORDER, rounded=True)
add_rect(s7, 8.32, 1.18, 4.46, 0.08, fill_rgb=BLUE, border_rgb=None)
add_textbox(s7, 8.54, 1.40, 4.05, 0.30, "POLICY COMPARISON (N = 6,164)", size=9.2, bold=True, color=MID_BLUE, font=FONT_MONO)
add_table(s7, 8.50, 1.78, 4.10, 2.30,
    ["Policy", "Saved", "Recall", "Wilson 95%", "FN"],
    [
        pol_row("Conservative 50%", 50),
        pol_row("Balanced 40%", 40),
        pol_row("Aggressive 30%", 30),
        pol_row("Ultra-Fast 20%", 20),
    ], col_widths=[1.28, 0.62, 0.64, 1.10, 0.46], font_size=7.8)
add_bullets(s7, 8.54, 4.28, 4.05, 2.40, [
    ("How the two-stage gate works.", "At step 61, traces scoring below 0.12 pass early (84.38%) and traces above 0.80 fail early (9.21%). Only the middle 6.41% run all 152 steps."),
    ("Statistical tie, then a coverage rule.", "Ultra-Fast saves 72.19% with 97.14% recall (19 escapes). Balanced saves 56.03% with 96.69% recall (22 escapes). The Wilson intervals overlap, so recall is a statistical tie. I keep Balanced because of a pre-defined 40% waveform coverage floor before early exit. Ultra-Fast is the maximum-savings alternative."),
], size=8.6, space_after=7)

# ================= SLIDE 8: ILLUSTRATIVE ATE ECONOMICS =================
s8 = new_slide()
add_header(s8, "07  Illustrative ATE Test-Floor Economics", "Illustrative ATE scaling: 56.0% time cut, 6,226 tester-hours, USD 1.34M per 10M SoC dies", 8)

add_rect(s8, 0.55, 1.18, 7.65, 5.65, fill_rgb=WHITE, border_rgb=BORDER, rounded=True)
s8.shapes.add_picture(os.path.join(charts_dir, "chart5_ate_economics.png"), Inches(0.68), Inches(1.48), width=Inches(7.38))

add_rect(s8, 8.42, 1.18, 4.36, 5.65, fill_rgb=WHITE, border_rgb=BORDER, rounded=True)
add_rect(s8, 8.42, 1.18, 4.36, 0.08, fill_rgb=NAVY, border_rgb=None)
add_textbox(s8, 8.64, 1.40, 3.95, 0.30, "ILLUSTRATIVE COST MODEL", size=9.2, bold=True, color=MID_BLUE, font=FONT_MONO)
add_rect(s8, 8.64, 1.76, 3.92, 0.68, fill_rgb=SOFT_BLUE, border_rgb=BORDER, rounded=True)
add_textbox(s8, 8.76, 1.84, 3.68, 0.54, "Illustrative ATE scaling scenario. Assumes test time scales with measured steps. Figures are assumptions, not dataset fields.", size=8.2, bold=True, color=NAVY, font=FONT_SANS)
add_table(s8, 8.64, 2.60, 3.92, 1.85,
    ["Baseline", "Sec Saved", "Hrs / 10M", "Testers Freed"],
    [
        ["2 sec / die", "1.121 s", "3,113 hrs", "0.44"],
        ["4 sec / die", "2.241 s", "6,226 hrs", "0.89"],
        ["6 sec / die", "3.362 s", "9,338 hrs", "1.33"],
    ], col_widths=[1.05, 0.92, 0.98, 0.97], font_size=8.1)
add_bullets(s8, 8.64, 4.62, 3.92, 2.08, [
    ("Base case at 4s and USD 0.06/s.", "Saves 2.241 seconds per die, freeing 0.89 testers (7,000 hrs/yr each) and avoiding USD 1.34M per 10M dies."),
    ("Full sensitivity range.", "Across 2 to 6 sec/die and USD 0.04 to 0.08/sec, annual ATE avoidance spans USD 448K to USD 2.69M."),
], size=8.9, space_after=7)

# ================= SLIDE 9: STRESS TESTS & DEPLOYMENT =================
s9 = new_slide()
add_header(s9, "08  Stress Tests, Limitations and Rollout Plan", "Model holds steady across 20 resamples and fits a phased shadow ATE pilot", 9)

add_rect(s9, 0.55, 1.18, 6.00, 5.65, fill_rgb=WHITE, border_rgb=BORDER, rounded=True)
add_rect(s9, 0.55, 1.18, 6.00, 0.08, fill_rgb=BLUE, border_rgb=None)
add_textbox(s9, 0.78, 1.40, 5.55, 0.30, "DEVIL'S ADVOCATE STRESS TESTS", size=9.2, bold=True, color=MID_BLUE, font=FONT_MONO)
add_bullets(s9, 0.78, 1.78, 5.55, 2.35, [
    ("20-seed stability check (40% prefix).", "Re-training on 20 random 80% subsamples kept holdout ROC-AUC at 0.9986 +/- 0.0005 (min 0.9974, max 0.9993) and recall at 94.94% +/- 1.64%."),
    ("Score calibration holds at the extremes.", "In the 0.0 to 0.1 tier (5,247 traces), actual abnormal rate was 0.00%. In the 0.8 to 1.0 tier (586 traces), actual abnormal rate was 99.49%."),
], size=9.3, space_after=8)
add_textbox(s9, 0.78, 4.18, 5.55, 0.28, "HONEST LIMITATIONS", size=9.2, bold=True, color=MID_BLUE, font=FONT_MONO)
add_bullets(s9, 0.78, 4.50, 5.55, 2.20, [
    ("Single sensor channel per wafer.", "UCR Wafer has no wafer-map x/y coordinates, PVT corner tags, or multi-site tester logs, so spatial clustering cannot be modeled here."),
    ("Escape cost varies by product tier.", "Missing 22 abnormal traces out of 665 (3.31%) may exceed automotive DPPM targets, so stricter thresholds are needed for safety-critical silicon."),
], size=9.2, space_after=8)

add_rect(s9, 6.78, 1.18, 6.00, 5.65, fill_rgb=WHITE, border_rgb=BORDER, rounded=True)
add_rect(s9, 6.78, 1.18, 6.00, 0.08, fill_rgb=NAVY, border_rgb=None)
add_textbox(s9, 7.02, 1.40, 5.55, 0.30, "RECOMMENDED 3-PHASE ATE ROLLOUT", size=9.2, bold=True, color=MID_BLUE, font=FONT_MONO)

phases = [
    ("PHASE 1  |  WEEKS 1 TO 4", "Shadow Mode Validation", "Run the 40% early-exit model silently alongside full ATE testing on 2 to 3 production lots. Verify real defect escape rate and handler latency with zero production risk."),
    ("PHASE 2  |  WEEKS 5 TO 8", "Enable Early Fail + Audit Sample", "Turn on early fail first because stopping clearly abnormal traces saves sequence time with zero escape risk. Keep a 5% random full-length audit stream feeding Isolation Forest."),
    ("PHASE 3  |  MONTH 3+", "Full Adaptive Early-Exit", "Activate early pass on high-volume lines once shadow DPPM meets quality targets. Retrain if KS drift exceeds the illustrative 0.10 trigger. Observed max train-test KS on this dataset is 0.0629."),
]
for idx, (pk, pt, pb) in enumerate(phases):
    py = 1.82 + idx * 1.62
    add_rect(s9, 7.02, py, 5.52, 1.44, fill_rgb=INSET_BG, border_rgb=BORDER, rounded=True)
    add_rect(s9, 7.02, py, 0.10, 1.44, fill_rgb=BLUE if idx < 2 else NAVY, border_rgb=None)
    add_textbox(s9, 7.24, py + 0.10, 5.15, 0.24, pk, size=8.3, bold=True, color=MID_BLUE, font=FONT_MONO)
    add_textbox(s9, 7.24, py + 0.34, 5.15, 0.28, pt, size=10.5, bold=True, color=NAVY, font=FONT_SANS)
    add_textbox(s9, 7.24, py + 0.64, 5.15, 0.74, pb, size=8.8, color=DARK_TXT, font=FONT_SANS, line_spacing=1.16)

prs.save(out_pptx)
print("DECK_SAVED", out_pptx)
