"""Estilo del reporte en ReportLab (mismo formato que los reportes de las Entregas 1 y 2)."""
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, Paragraph, Spacer, Table, TableStyle

PAGE_W, PAGE_H = letter
MARGIN = 1.9 * cm
TEXT_W = PAGE_W - 2 * MARGIN
NAVY = colors.HexColor("#1f3b5c")
GRAY = colors.HexColor("#555555")
HEAD_BG = colors.HexColor("#e8ecf2")
GRID = colors.HexColor("#b8b8b8")
HILITE = colors.HexColor("#fff4d6")

_ss = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("title", parent=_ss["Title"], fontName="Helvetica-Bold", fontSize=16.5, leading=20, spaceAfter=4),
    "subtitle": ParagraphStyle("subtitle", fontName="Helvetica", fontSize=10.5, leading=13, alignment=TA_CENTER, textColor=GRAY),
    "team": ParagraphStyle("team", fontName="Helvetica", fontSize=9.5, leading=12, alignment=TA_CENTER, textColor=GRAY, spaceAfter=8),
    "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=12.5, leading=15, textColor=NAVY, spaceBefore=7, spaceAfter=3),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10.2, leading=12.5, textColor=NAVY, spaceBefore=4, spaceAfter=2),
    "body": ParagraphStyle("body", fontName="Helvetica", fontSize=9.2, leading=11.6, alignment=TA_JUSTIFY, spaceAfter=4),
    "bullet": ParagraphStyle("bullet", fontName="Helvetica", fontSize=9.2, leading=11.6, alignment=TA_JUSTIFY, leftIndent=11,
                             bulletIndent=2, spaceAfter=1.5),
    "caption": ParagraphStyle("caption", fontName="Helvetica", fontSize=7.8, leading=9.5, alignment=TA_CENTER, textColor=GRAY,
                              spaceBefore=1, spaceAfter=6),
    "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=7.9, leading=9.4),
    "cellb": ParagraphStyle("cellb", fontName="Helvetica-Bold", fontSize=7.9, leading=9.4),
    "head": ParagraphStyle("head", fontName="Helvetica-Bold", fontSize=7.9, leading=9.4),
    "box": ParagraphStyle("box", fontName="Helvetica", fontSize=9.2, leading=11.8, alignment=TA_JUSTIFY),
    "ref": ParagraphStyle("ref", fontName="Helvetica", fontSize=8.2, leading=10, leftIndent=11, bulletIndent=2, spaceAfter=1),
    "code": ParagraphStyle("code", fontName="Courier", fontSize=7.8, leading=9.4, leftIndent=8, spaceAfter=3,
                           backColor=colors.HexColor("#f4f4f4")),
}


def P(text, style="body"):
    return Paragraph(text, S[style])


def bullets(items, style="bullet"):
    return [Paragraph(t, S[style], bulletText="•") for t in items]


def figure(path, caption, width=1.0, max_h=None):
    path = Path(path)
    w0, h0 = PILImage.open(path).size
    w = TEXT_W * width
    h = w * h0 / w0
    if max_h and h > max_h:
        h = max_h
        w = h * w0 / h0
    return KeepTogether([Image(str(path), width=w, height=h), Paragraph(caption, S["caption"])])


def table(rows, caption=None, col_widths=None, highlight_rows=(), bold_rows=(), font_size=None):
    """rows[0] = encabezado. Celdas str se envuelven en Paragraph."""
    st_cell = S["cell"] if font_size is None else ParagraphStyle("c2", parent=S["cell"], fontSize=font_size, leading=font_size * 1.2)
    st_b = ParagraphStyle("cb2", parent=st_cell, fontName="Helvetica-Bold")
    data = []
    for i, r in enumerate(rows):
        style = st_b if (i == 0 or i in bold_rows) else st_cell
        data.append([c if not isinstance(c, str) else Paragraph(c, style) for c in r])
    t = Table(data, colWidths=col_widths, repeatRows=1, hAlign="CENTER")
    ts = [("BACKGROUND", (0, 0), (-1, 0), HEAD_BG), ("GRID", (0, 0), (-1, -1), 0.4, GRID),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 1.6),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6), ("LEFTPADDING", (0, 0), (-1, -1), 3.5), ("RIGHTPADDING", (0, 0), (-1, -1), 3.5)]
    for r in highlight_rows:
        ts.append(("BACKGROUND", (0, r), (-1, r), HILITE))
    t.setStyle(TableStyle(ts))
    out = [t]
    if caption:
        out.append(Paragraph(caption, S["caption"]))
    return KeepTogether(out)


def box(paragraphs, bg=colors.HexColor("#eef3f9")):
    t = Table([[paragraphs]], colWidths=[TEXT_W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("BOX", (0, 0), (-1, -1), 0.6, NAVY),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t


def footer(label):
    def draw(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.8)
        canvas.setFillColor(GRAY)
        canvas.drawRightString(PAGE_W - MARGIN, 1.1 * cm, f"{label} · página {doc.page}")
        canvas.restoreState()
    return draw


def fmt(x, d=3):
    return f"{x:.{d}f}"


def thousands(x, d=0):
    """1 234 567 con espacio fino como separador (convención del reporte)."""
    s = f"{x:,.{d}f}".replace(",", " ")
    return s


def money_m(x):
    return f"{x / 1e6:.2f} M"


SPACER = Spacer(1, 4)
