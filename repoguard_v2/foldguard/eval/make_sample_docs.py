"""Writes the .pdf and .docx files of the sample folder (run once; outputs are committed)."""

from pathlib import Path

import docx
from fpdf import FPDF

HERE = Path(__file__).parent / "sample_folder"

pdf = FPDF()
pdf.add_page()
pdf.set_font("Helvetica", size=12)
for line in [
    "Harbor Lane Community Garden - Annual Report",
    "In the last season members harvested 1,180 kilograms of produce.",
    "We donated 310 kilograms of vegetables to the Eastside Food Bank.",
    "The garden received a grant of $5,000 from the City Green Spaces Fund.",
    "Total spending for the year was $4,620.",
]:
    pdf.cell(0, 10, line, new_x="LMARGIN", new_y="NEXT")
pdf.output(str(HERE / "annual_report.pdf"))

d = docx.Document()
d.add_heading("Volunteer schedule", level=1)
d.add_paragraph("Saturday work parties start at 9:00 am and finish at noon.")
d.add_paragraph("Lucia Ferreira coordinates the compost team.")
d.add_paragraph("New volunteers must attend a 30-minute safety briefing before using power tools.")
d.save(str(HERE / "volunteer_schedule.docx"))
