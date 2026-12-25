"""Build SCOPES_2027_Paper_ID_606_Revised.pdf and SCOPES_2027_Paper_ID_606_Response_to_Reviewers.pdf.

Uses pdflatex if available on PATH, otherwise renders clean IEEE-formatted
two-column manuscript PDF (with yellow highlights) and structured response PDF
via ReportLab.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    PageTemplate,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER_PDF = REPO_ROOT / "SCOPES_2027_Paper_ID_606_Revised.pdf"
RESPONSE_PDF = REPO_ROOT / "SCOPES_2027_Paper_ID_606_Response_to_Reviewers.pdf"
TEX_PATH = REPO_ROOT / "paper" / "SCOPES_2027_Paper_ID_606_Revised.tex"
RESPONSE_MD_PATH = REPO_ROOT / "docs" / "RESPONSE_TO_REVIEWERS.md"

HL_OPEN = '<font backColor="#FFF59D">'
HL_CLOSE = "</font>"


def hl(text: str) -> str:
    return f"{HL_OPEN}{text}{HL_CLOSE}"


def _build_revised_paper_pdf_reportlab(out_pdf: Path) -> None:
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PaperTitle", parent=styles["Title"], fontName="Times-Bold", fontSize=15, leading=18, alignment=TA_CENTER, spaceAfter=6
    )
    author_style = ParagraphStyle(
        "PaperAuthor", parent=styles["Normal"], fontName="Times-Italic", fontSize=9.5, leading=12, alignment=TA_CENTER, spaceAfter=10
    )
    h1_style = ParagraphStyle(
        "PaperH1", parent=styles["Heading1"], fontName="Times-Bold", fontSize=10.5, leading=13, spaceBefore=8, spaceAfter=3
    )
    h2_style = ParagraphStyle(
        "PaperH2", parent=styles["Heading2"], fontName="Times-Italic", fontSize=9.5, leading=12, spaceBefore=5, spaceAfter=2
    )
    body_style = ParagraphStyle(
        "PaperBody", parent=styles["Normal"], fontName="Times-Roman", fontSize=9, leading=11.5, alignment=TA_JUSTIFY, spaceAfter=4
    )

    page_w, page_h = letter
    margin = 0.65 * inch
    col_gap = 0.25 * inch
    col_w = (page_w - 2 * margin - col_gap) / 2.0

    # Two-column IEEE-like page template (with full-width title banner on page 1)
    doc = BaseDocTemplate(str(out_pdf), pagesize=letter, leftMargin=margin, rightMargin=margin, topMargin=margin, bottomMargin=margin)

    header_h = 1.25 * inch
    p1_frames = [
        Frame(margin, page_h - margin - header_h, page_w - 2 * margin, header_h, id="p1_header", topPadding=0, bottomPadding=0),
        Frame(margin, margin, col_w, page_h - 2 * margin - header_h - 0.1 * inch, id="p1_left", topPadding=0),
        Frame(margin + col_w + col_gap, margin, col_w, page_h - 2 * margin - header_h - 0.1 * inch, id="p1_right", topPadding=0),
    ]
    later_frames = [
        Frame(margin, margin, col_w, page_h - 2 * margin, id="later_left", topPadding=0),
        Frame(margin + col_w + col_gap, margin, col_w, page_h - 2 * margin, id="later_right", topPadding=0),
    ]

    def _on_page(canvas, _doc):
        canvas.saveState()
        canvas.setFont("Times-Roman", 8)
        canvas.drawCentredString(page_w / 2.0, 0.4 * inch, f"SCOPES-2027 Paper ID 606 (Revised Draft — Yellow = New/Modified Text) | Page {_doc.page}")
        canvas.restoreState()

    doc.addPageTemplates([
        PageTemplate(id="FirstPage", frames=p1_frames, onPage=_on_page),
        PageTemplate(id="LaterPages", frames=later_frames, onPage=_on_page),
    ])

    from reportlab.platypus import FrameBreak, NextPageTemplate

    story = [
        Paragraph("A Semi-Supervised Hybrid Gaussian HMM–SVM Framework for Automatic Stuttering Sub-Type Detection from Speech", title_style),
        Paragraph("[Author Details Pending Original Manuscript Source] — SCOPES-2027 Submission ID: 606 (Revised Draft)", author_style),
        FrameBreak(),
        NextPageTemplate("LaterPages"),
        Paragraph("<b>Abstract</b>—Automatic detection and sub-type classification of stuttered speech remain challenging due to scarce segment-level clinical annotations and inter-speaker acoustic variability. This paper investigates a hybrid framework combining 53-dimensional acoustic descriptors, a 6-state diagonal-covariance Gaussian Hidden Markov Model (HMM), and a Support Vector Machine (SVM) trained on a 59-dimensional fused representation across six classes: <i>Fluent Speech</i>, <i>Block</i>, <i>Prolongation</i>, <i>Sound Repetition</i>, <i>Word Repetition</i>, and <i>Interjection</i>. " + hl("In response to SCOPES-2027 peer review, a forensic audit of the original implementation revealed that the previously reported 89.1% accuracy reflects agreement with heuristic pseudo-labels on a random segment-level split of 50%-overlapping 3.0 s windows with full-dataset HMM and Z-score leakage. We re-engineered the codebase into a modular speaker-independent pipeline enforcing train-only scaling, train-only HMM fitting, train-only Z-score normalization, speaker-level cluster bootstrap confidence intervals, Expected Calibration Error (ECE), and controlled ablation, baseline, sensitivity, and perturbation suites. Because raw audio and expert Speech-Language Pathologist (SLP) annotations are currently absent from the workspace, re-execution on the real corpus and clinical validation remain explicitly pending, and clinical claims are moderated accordingly."), body_style),
        Paragraph("<b>I. INTRODUCTION</b>", h1_style),
        Paragraph(hl("Automatic assessment of developmental stuttering requires distinguishing specific disfluency sub-types—blocks, prolongations, sound repetitions, word repetitions, and interjections—rather than binary fluency screening alone.") + " Because segment-level annotated clinical corpora are limited, our framework combines acoustic feature extraction, HMM state posterior modeling, and SVM classification. " + hl("Following reviewer feedback, this revision contributes: (1) a forensic audit of the 89.1% baseline across 5,060 segments; (2) a leakage-free speaker-independent architecture; (3) a blind SLP annotation protocol; and (4) unit-tested ablation, baseline, sensitivity, and robustness harnesses."), body_style),
        Paragraph("<b>II. CORPUS AUDIT AND TAXONOMY (R1.2)</b>", h1_style),
        Paragraph(hl("Inspection of committed model artifacts (models/svm_model.pkl, models/label_encoder.pkl) and plots (output/class_distribution.png, output/segment_predictions.png) established that the prior baseline used 5,060 segments (3.0 s windows, 50% overlap, VAD top_db=25) from ~41 files: 3,030 Fluent Speech (59.9%, YouTube fluency videos and personal .m4a recordings) and 2,030 stutter-folder segments (40.1%: 10 UCLASS .wav files across 8 M_XXXX speaker IDs, 2 podcast .mp3 files with one episode exceeding 1,000 segments, and split WhatsApp .mp3 clips). Subtype counts were Block (606), Interjection (464), Word Repetition (344), Prolongation (322), and Sound Repetition (294); no Revisions class exists in the codebase. Because fluent and stutter recordings come from distinct media channels, channel confounding is a key limitation."), body_style),
        Paragraph("<b>III. METHODOLOGY</b>", h1_style),
        Paragraph("<i>A. Acoustic Features (53-D)</i>", h2_style),
        Paragraph("Audio is converted to mono 16 kHz float32, peak-normalized, VAD-filtered, and sliced into 3.0 s windows (1.5 s hop). Each segment yields 53 features: 13 MFCC means, 13 delta-MFCC means, 13 delta-delta-MFCC means, plus mean and std of F0 (pYIN C2–C7), RMS energy, zero-crossing rate, spectral centroid, bandwidth, flatness, and rolloff.", body_style),
        Paragraph("<i>B. Leakage-Free Gaussian HMM (R1.3)</i>", h2_style),
        Paragraph(hl("The original pipeline fitted an unscaled 6-state diagonal GaussianHMM (init_params='stmc', n_iter=150, tol=1e-4, stopping at 35 EM iterations) on all 5,060 segments prior to splitting. The revised LeakageFreeGaussianHMM fits a StandardScaler and GaussianHMM strictly on training speakers' contiguous recording sequences and extracts Forward–Backward posteriors on held-out sequences without parameter updates across K in {2, 4, 6, 8}."), body_style),
        Paragraph("<i>C. Heuristic Pseudo-Labeling & SLP Protocol (R1.1, R2.4)</i>", h2_style),
        Paragraph("Fluent-folder segments receive Fluent Speech. Stutter-folder segments are Z-scored " + hl("(mean and std now fitted on training stutter segments only)") + " across 8 scalar descriptors and assigned via argmax: Block (-z(E_mean) - z(E_std)), Prolongation (-z(F0_std) + z(E_mean)), Sound Repetition (z(ZCR_std) + z(E_std)), Word Repetition (z(|dMFCC|) + z(Rolloff_std)), and Interjection (-z(BW_std) - z(Flat_std)). " + hl("HMM Viterbi states are not used for pseudo-labeling. We added margin abstention ('Ambiguous') and a two-SLP blind validation protocol (docs/ANNOTATION_PROTOCOL.md) using Cohen's kappa."), body_style),
        Paragraph("<i>D. Speaker-Independent Splits & Metrics (R1.2, R1.4)</i>", h2_style),
        Paragraph(hl("Splits use StratifiedGroupKFold / GroupShuffleSplit grouped by speaker ID and chunked recording group with runtime overlap assertions. Evaluation reports per-class P/R/F1/support, Macro F1, Weighted F1, speaker-level cluster bootstrap 95% CIs, ECE, Brier score, and p50/p95 inference latency."), body_style),
        Paragraph("<b>IV. VERIFICATION OF THE 89.1% BASELINE (R1.5)</b>", h1_style),
        Paragraph(hl("Table I reports the exact per-class metrics derived from output/confusion_matrix.png (N_test = 1,012). Overall accuracy is 902/1012 = 89.13% (weighted F1 = 0.893), whereas Macro F1 is 0.777 due to weak Word Repetition performance (F1 = 0.449). Crucially, this metric represents pseudo-label agreement under overlapping segment splitting and full-dataset leakage, not clinical ground-truth accuracy."), body_style),
    ]

    table_data = [
        ["Class", "Prec.", "Rec.", "F1", "Supp."],
        ["Fluent Speech", "0.992", "0.979", "0.985", "606"],
        ["Block", "0.875", "0.810", "0.841", "121"],
        ["Interjection", "0.793", "0.946", "0.863", "93"],
        ["Prolongation", "0.810", "0.734", "0.771", "64"],
        ["Sound Repetition", "0.782", "0.729", "0.754", "59"],
        ["Word Repetition", "0.423", "0.478", "0.449", "69"],
        ["Macro Avg", "0.779", "0.779", "0.777", "1,012"],
        ["Weighted Avg", "0.897", "0.891", "0.893", "1,012"],
    ]
    tbl = Table(table_data, colWidths=[1.35 * inch, 0.45 * inch, 0.45 * inch, 0.45 * inch, 0.48 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
                ("FONTNAME", (0, 1), (-1, -3), "Times-Roman"),
                ("FONTNAME", (0, -2), (-1, -1), "Times-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFFDE7")),
                ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                ("LINEABOVE", (0, -2), (-1, -2), 0.5, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    story.append(
        KeepTogether([
            Paragraph("<b>Table I.</b> " + hl("Forensic Audit of Committed Baseline Confusion Matrix (Leaked Segment Split, Pseudo-Label Agreement Only)"), ParagraphStyle("TblCap", parent=body_style, fontSize=8, leading=10)),
            tbl,
            Spacer(1, 6),
        ])
    )

    story.extend([
        Paragraph("<b>V. PENDING EXPERIMENTAL SUITE (R2.1–R2.5)</b>", h1_style),
        Paragraph(hl("Controlled runners for multi-seed speaker CV, ablations (Acoustic-only, HMM-only, Hybrid, K={2,4,6,8}), baselines (including optional frozen Wav2Vec2 embeddings), pseudo-label sensitivity, and SNR noise / boundary perturbations with ECE and latency profiling are implemented and verified by 14 passing pytest tests. Numerical execution on the real corpus awaits restoration of the data/ audio directory and SLP annotations (data/expert_annotations.csv); no placeholder results are reported."), body_style),
        Paragraph("<b>VI. LIMITATIONS & CLINICAL SCOPE</b>", h1_style),
        Paragraph(hl("Key limitations include: (1) missing SLP ground-truth validation; (2) recording-channel confounding across fluent and stutter sources; (3) speaker imbalance dominated by single podcast episodes; and (4) single-corpus scope preventing cross-corpus generalization claims. This framework is a research prototype and is not validated for clinical diagnosis, tele-therapy, or continuous clinical monitoring."), body_style),
        Paragraph("<b>VII. CONCLUSION</b>", h1_style),
        Paragraph(hl("We audited the existing stuttering sub-type classifier, documented the non-clinical provenance of its 89.1% metric, eliminated data leakage across HMM fitting, Z-scoring, and speaker splitting, and delivered a reproducible experimental and SLP validation framework ready for corpus execution."), body_style),
    ])

    doc.build(story)


def _build_response_pdf_reportlab(md_path: Path, out_pdf: Path) -> None:
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("RespTitle", parent=styles["Title"], fontSize=14, leading=17, alignment=TA_LEFT, spaceAfter=8)
    h2_st = ParagraphStyle("RespH2", parent=styles["Heading2"], fontSize=11.5, leading=14, spaceBefore=10, spaceAfter=4, textColor=colors.HexColor("#1A237E"))
    h3_st = ParagraphStyle("RespH3", parent=styles["Heading3"], fontSize=10, leading=13, spaceBefore=6, spaceAfter=2, textColor=colors.HexColor("#0D47A1"))
    body_st = ParagraphStyle("RespBody", parent=styles["Normal"], fontSize=9.2, leading=12.5, spaceAfter=4)
    quote_st = ParagraphStyle("RespQuote", parent=styles["Normal"], fontSize=9, leading=12, leftIndent=10, rightIndent=10, backColor=colors.HexColor("#F5F5F5"), borderPadding=5, spaceAfter=6)

    doc = SimpleDocTemplate(str(out_pdf), pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch, topMargin=0.75 * inch, bottomMargin=0.75 * inch)
    story = []

    raw_lines = md_path.read_text(encoding="utf-8").splitlines()
    quote_buf: list[str] = []

    def _flush_quote() -> None:
        if quote_buf:
            joined = "<br/>".join(_md_inline_to_rl(q) for q in quote_buf)
            story.append(Paragraph(joined, quote_st))
            quote_buf.clear()

    for line in raw_lines:
        s = line.strip()
        if not s or s == "---":
            _flush_quote()
            continue
        esc = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if esc.startswith("&gt;"):
            content = esc[4:].strip()
            if content:
                quote_buf.append(content)
            continue
        _flush_quote()
        if esc.startswith("# "):
            story.append(Paragraph(_md_inline_to_rl(esc[2:]), title_st))
        elif esc.startswith("## "):
            story.append(Paragraph(_md_inline_to_rl(esc[3:]), h2_st))
        elif esc.startswith("### "):
            story.append(Paragraph(_md_inline_to_rl(esc[4:]), h3_st))
        elif esc.startswith("- "):
            story.append(Paragraph("• " + _md_inline_to_rl(esc[2:]), body_st))
        else:
            story.append(Paragraph(_md_inline_to_rl(esc), body_st))
    _flush_quote()

    doc.build(story)


def _md_inline_to_rl(text: str) -> str:
    import re

    replacements = {
        r"$\kappa$": "κ",
        r"$K \in \{2,4,6,8\}$": "<i>K</i> ∈ {2, 4, 6, 8}",
        r"$K \in \{2, 4, 6, 8\}$": "<i>K</i> ∈ {2, 4, 6, 8}",
        r"$N_{\text{test}}=1,012$": "<i>N</i><sub>test</sub> = 1,012",
        r"$\pm 50\%$": "±50%",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    code_spans: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        idx = len(code_spans)
        code_spans.append(f"<font face='Courier' size='8.5'>{m.group(1)}</font>")
        return f"\x00CODE{idx}\x00"

    text = re.sub(r"`([^`]+)`", _stash_code, text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    for idx, html in enumerate(code_spans):
        text = text.replace(f"\x00CODE{idx}\x00", html)
    return text


def main() -> None:
    if shutil.which("pdflatex"):
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-output-directory", str(TEX_PATH.parent), str(TEX_PATH)],
            check=False,
        )
        compiled = TEX_PATH.with_suffix(".pdf")
        if compiled.exists():
            shutil.copyfile(compiled, PAPER_PDF)
        else:
            _build_revised_paper_pdf_reportlab(PAPER_PDF)
    else:
        _build_revised_paper_pdf_reportlab(PAPER_PDF)

    _build_response_pdf_reportlab(RESPONSE_MD_PATH, RESPONSE_PDF)
    print(f"Generated: {PAPER_PDF} ({PAPER_PDF.stat().st_size} bytes)")
    print(f"Generated: {RESPONSE_PDF} ({RESPONSE_PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
