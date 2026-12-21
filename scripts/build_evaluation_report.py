"""Rebuild only Ezzat's evaluation pages; preserve report pages 1-2.

Install: pip install reportlab pypdf markdown beautifulsoup4 pillow
Run from any directory: python scripts/build_evaluation_report.py
No training or notebook execution occurs. Markdown is the editable report source.
"""
from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
import re
import shutil

from bs4 import BeautifulSoup
import markdown
from PIL import Image as PillowImage
from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, ListFlowable, ListItem, PageBreak, Paragraph,
    Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
WIDTH = A4[0] - 96
INK = colors.HexColor("#19364c")
MUTED = colors.HexColor("#486176")
LINE = colors.HexColor("#ccdae4")


def register_fonts(font_dir: Path | None):
    if font_dir is None:
        candidates = [Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/liberation2")]
        font_dir = next((p for p in candidates if p.exists()), None)
    if font_dir is None:
        raise RuntimeError("Pass --font-dir with Arial or Liberation Sans TTF files.")
    names = ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf")
    if not (font_dir / names[0]).exists():
        names = tuple("LiberationSans-" + s + ".ttf" for s in ("Regular", "Bold", "Italic", "BoldItalic"))
    for role, filename in zip(("Body", "Body-Bold", "Body-Italic", "Body-BoldItalic"), names):
        pdfmetrics.registerFont(TTFont(role, str(font_dir / filename)))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic", boldItalic="Body-BoldItalic")


def build_story(source: str):
    body = ParagraphStyle("EvaluationBody", fontName="Body", fontSize=9.1,
                          leading=12, textColor=INK, spaceAfter=7)
    heading = ParagraphStyle("EvaluationHeading", parent=body, fontName="Body-Bold",
                             fontSize=18, leading=22, spaceAfter=11, keepWithNext=True)
    subhead = ParagraphStyle("EvaluationSubhead", parent=body, fontName="Body-Bold",
                             fontSize=11, leading=14, spaceBefore=5, spaceAfter=6, keepWithNext=True)
    caption = ParagraphStyle("EvaluationCaption", parent=body, fontSize=8,
                             leading=10.5, textColor=MUTED, spaceAfter=8)
    cell_style = ParagraphStyle("EvaluationCell", parent=body, fontSize=7.8,
                                leading=10.1, spaceAfter=0)
    header_style = ParagraphStyle("EvaluationTableHeader", parent=cell_style,
                                  fontName="Body-Bold", textColor=colors.white)
    code_style = ParagraphStyle("EvaluationCode", fontName="Courier", fontSize=8.4,
                                leading=11.5, backColor=colors.HexColor("#edf3f7"),
                                borderPadding=7, spaceBefore=5, spaceAfter=12)

    def inline(node):
        html = node.decode_contents()
        html = re.sub(r"<code>(.*?)</code>", r'<font name="Courier">\1</font>', html, flags=re.S)
        html = html.replace("<strong>", "<b>").replace("</strong>", "</b>")
        html = html.replace("<em>", "<i>").replace("</em>", "</i>")
        return html

    story = []
    pages = source.split("<!-- pagebreak -->")
    for page_number, page in enumerate(pages):
        if page_number:
            story.append(PageBreak())
        soup = BeautifulSoup(markdown.markdown(page, extensions=["tables", "fenced_code"]), "html.parser")
        for node in soup.children:
            if not getattr(node, "name", None):
                continue
            if node.name in ("h1", "h2", "h3"):
                story.append(Paragraph(inline(node), heading if node.name == "h1" else subhead))
            elif node.name == "p" and node.find("img"):
                src = node.img["src"]
                path = DOCS / src
                with PillowImage.open(path) as im:
                    iw, ih = im.size
                story.append(Image(str(path), width=WIDTH, height=WIDTH * ih / iw))
                story.append(Spacer(1, 4))
            elif node.name == "p":
                style = caption if node.get_text().startswith("Figure ") else body
                story.append(Paragraph(inline(node), style))
            elif node.name == "table":
                rows = node.find_all("tr")
                data = [[Paragraph(inline(c), header_style if c.name == "th" else cell_style)
                         for c in row.find_all(["th", "td"])] for row in rows]
                n = len(data[0])
                # First column holds labels; remaining columns are numeric except failure notes.
                widths = {2: [.34, .66],
                          3: [.28, .34, .38],
                          4: [0.43, .12, .19, .26],
                          5: [.40, .14, .14, .14, .18],
                          6: [.34, .06, .12, .12, .12, .24]}[n]
                header_text = rows[0].get_text(" ", strip=True)
                if "Observed candidate" in header_text:
                    widths = [.14, .16, .09, .61]
                elif "Original model" in header_text:
                    widths = [.28, .18, .18, .18, .18]
                elif "Mean Dice" in header_text:
                    widths = [.24, .11, .18, .18, .29]
                elif "Input condition" in header_text:
                    widths = [.46, .10, .20, .24]
                elif "Fitted decision rule" in header_text:
                    widths = [.37, .63]
                elif "Predicted no tumor" in header_text:
                    widths = [.34, .33, .33]
                elif "Location" in header_text and "Responsibility" in header_text:
                    widths = [.22, .43, .35]
                table = Table(data, colWidths=[WIDTH * x for x in widths], repeatRows=1, hAlign="LEFT")
                table.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), INK),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LINEBELOW", (0, 1), (-1, -1), .35, LINE),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f8fa")]),
                ]))
                story.extend([table, Spacer(1, 8)])
            elif node.name == "pre":
                story.append(Preformatted(node.get_text().rstrip(), code_style))
            elif node.name in ("ul", "ol"):
                items = [ListItem(Paragraph(inline(li), body), leftIndent=0)
                         for li in node.find_all("li", recursive=False)]
                story.append(ListFlowable(items, bulletType="1" if node.name == "ol" else "bullet",
                                          leftIndent=14, bulletFontName="Body", bulletFontSize=8))
                story.append(Spacer(1, 5))
            else:
                raise ValueError(f"Unsupported report element: {node.name}")
    return story, len(pages)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(LINE)
    canvas.line(48, 35, A4[0] - 48, 35)
    canvas.setFont("Body", 7.4)
    canvas.setFillColor(MUTED)
    canvas.drawString(48, 22, "CCS4505 Digital Image Processing / Project 12")
    canvas.drawRightString(A4[0] - 48, 22, str(doc.page + 2))
    canvas.restoreState()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-dir", type=Path)
    args = parser.parse_args()
    register_fonts(args.font_dir)
    target = DOCS / "report.pdf"
    original = PdfReader(BytesIO(target.read_bytes()))
    source = (DOCS / "evaluation.md").read_text(encoding="utf-8")
    story, expected_pages = build_story(source)
    output = BytesIO()
    SimpleDocTemplate(output, pagesize=A4, leftMargin=48, rightMargin=48,
                      topMargin=43, bottomMargin=48, title="Brain Tumor Detection - Evaluation",
                      author="Mohammad A. Ezzat").build(story, onFirstPage=footer, onLaterPages=footer)
    evaluation = PdfReader(BytesIO(output.getvalue()))
    if len(evaluation.pages) != expected_pages:
        raise RuntimeError(f"Evaluation content overflow: expected {expected_pages} pages, got {len(evaluation.pages)}. Original report was not changed.")
    writer = PdfWriter()
    writer.add_page(original.pages[0])
    writer.add_page(original.pages[1])
    for page in evaluation.pages:
        writer.add_page(page)
    writer.add_outline_item(title="Dataset and image processing (original pipeline)", page_number=0)
    writer.add_outline_item(title="Features and position (original pipeline)", page_number=1)
    for index, section in enumerate(source.split("<!-- pagebreak -->")):
        title = re.search(r"^# (.+)$", section, flags=re.M)
        if title:
            writer.add_outline_item(title=title.group(1), page_number=index + 2)
    writer.add_metadata({"/Title": "Brain Tumor Detection in MRI", "/Author": "CCS4505 Project 12 team; evaluation revision by Mohammad A. Ezzat"})
    merged = BytesIO()
    writer.write(merged)
    # Confirm the shared pages retain their text and drawing streams before writing.
    checked = PdfReader(BytesIO(merged.getvalue()))
    for i in (0, 1):
        assert checked.pages[i].extract_text() == original.pages[i].extract_text()
        assert checked.pages[i].get_contents().get_data() == original.pages[i].get_contents().get_data()
    target.write_bytes(merged.getvalue())
    preview = ROOT / "site" / "assets" / "course-report.pdf"
    shutil.copyfile(target, preview)
    notes = BeautifulSoup(markdown.markdown(source.replace("<!-- pagebreak -->", "<hr>"),
                                            extensions=["tables", "fenced_code", "toc"]), "html.parser")
    for h in notes.find_all("h2"):
        h.name = "h3"
    for h in notes.find_all("h1"):
        h.name = "h2"
    for img in notes.find_all("img"):
        img["src"] = img["src"].replace("images/", "assets/")
        img["loading"] = "lazy"
    for table in notes.find_all("table"):
        wrapper = notes.new_tag("div", attrs={"class": "results-card evidence-table-scroll",
                                               "role": "region", "aria-label": "Evaluation evidence table",
                                               "tabindex": "0"})
        table.wrap(wrapper)
        for th in table.find_all("th"):
            th["scope"] = "col"
    html = ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>Evaluation notes | MRI Slice Lab</title><link rel="stylesheet" href="styles.css">'
            '</head><body><header class="nav"><div class="wrap nav-inner">'
            '<a class="brand" href="index.html#results">MRI Slice Lab</a>'
            '<nav aria-label="Evaluation navigation"><a href="index.html#results">Back to results</a>'
            '<a class="nav-cta" href="assets/course-report.pdf">Read report PDF</a></nav></div></header>'
            '<main class="wrap evaluation-notes"><h1>Evaluation notes</h1>'
            '<p>Original and final experiments, with the saved evidence for Ezzat\'s presentation.</p>'
            + str(notes) + '</main></body></html>\n')
    (ROOT / "site" / "evaluation.html").write_text(html, encoding="utf-8")
    print(f"Wrote {target}: {len(checked.pages)} pages; shared pages 1-2 preserved.")
    print(f"Copied the same PDF to {preview} for branch preview and publication.")
    print("Generated site/evaluation.html from docs/evaluation.md.")


if __name__ == "__main__":
    main()
