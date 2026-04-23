from __future__ import annotations

import argparse
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def build_pdf(markdown_path: Path, pdf_path: Path) -> None:
    lines = markdown_path.read_text(encoding="utf-8").splitlines()

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleStyle",
        parent=styles["Heading1"],
        fontSize=18,
        leading=22,
        spaceAfter=8,
    )
    h2_style = ParagraphStyle(
        "H2Style",
        parent=styles["Heading2"],
        fontSize=14,
        leading=18,
        spaceBefore=10,
        spaceAfter=4,
    )
    h3_style = ParagraphStyle(
        "H3Style",
        parent=styles["Heading3"],
        fontSize=12,
        leading=16,
        spaceBefore=8,
        spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "BodyStyle",
        parent=styles["BodyText"],
        fontSize=10.5,
        leading=14,
        spaceAfter=3,
    )
    bullet_style = ParagraphStyle(
        "BulletStyle",
        parent=body_style,
        leftIndent=12,
        bulletIndent=0,
    )

    story = []
    in_code_block = False

    for raw in lines:
        line = raw.rstrip()

        if line.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            story.append(Paragraph(line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), body_style))
            continue
        if not line.strip():
            story.append(Spacer(1, 4))
            continue

        escaped = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

        if line.startswith("# "):
            story.append(Paragraph(escaped[2:].strip(), title_style))
            continue
        if line.startswith("## "):
            story.append(Paragraph(escaped[3:].strip(), h2_style))
            continue
        if line.startswith("### "):
            story.append(Paragraph(escaped[4:].strip(), h3_style))
            continue
        if line.startswith("- "):
            story.append(Paragraph(escaped[2:].strip(), bullet_style, bulletText="\u2022"))
            continue
        if line[:2].isdigit() and line[1:3] == ". ":
            story.append(Paragraph(escaped, body_style))
            continue

        story.append(Paragraph(escaped, body_style))

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=markdown_path.stem,
    )
    doc.build(story)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a markdown file to a simple PDF.")
    parser.add_argument("--input", required=True, help="Input markdown path")
    parser.add_argument("--output", required=True, help="Output PDF path")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    build_pdf(input_path, output_path)
    print(f"PDF written to: {output_path}")


if __name__ == "__main__":
    main()
