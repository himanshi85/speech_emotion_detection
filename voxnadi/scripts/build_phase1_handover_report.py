"""Build the editable Phase I report from its academic format reference."""
import csv
import hashlib
from io import BytesIO
import re
import sys
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/thesis/handover/phase1-v1"
REFERENCE_SHA = "975cc1fe25f25d89bbd587974e7dd9d6b7b49f4812f9d004155b027aef4d110e"
CONTENTS = (
    (2, "Supervisor Approval Page"), (3, "Acknowledgement"), (3, "Abstract"),
    (5, "Chapter 1 Introduction"), (6, "Chapter 2 Literature Review"),
    (8, "Chapter 3 Methodology"), (12, "Chapter 4 Work Progress up to the Mid Semester Presentation"),
    (13, "Chapter 5 Preliminary Results and Outcomes"),
    (18, "Chapter 6 Future Work up to the Phase I End Presentation"),
    (20, "References"), (21, "Appendix A Review and Reproduction"),
)


def style_run(run, points=None, bold=None, italic=None):
    run.font.name = "Times New Roman"
    run.font.color.rgb = RGBColor(0, 0, 0)
    if points is not None:
        run.font.size = Pt(points)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    return run


def plain(text):
    return re.sub(r"\*\*([^*]+)\*\*", r"\1", text)


def table(doc, rows, fractions=None):
    tbl = doc.add_table(rows=0, cols=len(rows[0]))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    if fractions is None:
        fractions = [1/len(rows[0])]*len(rows[0])
    for i,w in enumerate(fractions):
        tbl.columns[i].width = Inches(6.7*w)
    for n,row in enumerate(rows):
        target = tbl.add_row()
        props = target._tr.get_or_add_trPr()
        props.append(OxmlElement("w:cantSplit"))
        if n == 0:
            props.append(OxmlElement("w:tblHeader"))
        for cell,value,w in zip(target.cells,row,fractions):
            cell.width = Inches(6.7*w)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            style_run(p.add_run(plain(value)),10.5,bold=n==0)
            if n==0:
                fill = OxmlElement("w:shd")
                fill.set(qn("w:fill"),"ECF1F6")
                cell._tc.get_or_add_tcPr().append(fill)
    rules=OxmlElement("w:tblBorders")
    for edge in ("top","left","bottom","right","insideH","insideV"):
        rule=OxmlElement("w:"+edge)
        rule.set(qn("w:val"),"single")
        rule.set(qn("w:sz"),"4")
        rule.set(qn("w:color"),"C1CAD3")
        rules.append(rule)
    tbl._tbl.tblPr.append(rules)


def benchmark_table(doc):
    with (OUT/"metrics/benchmark_comparison.csv").open(encoding="utf-8") as f:
        records=list(csv.DictReader(f))
    rows=[["Benchmark","Model","Clips","Macro F1","UAR","Accuracy"]]
    for r in records:
        cells=[f"{float(r[k+'_mean']):.3f} ± {float(r[k+'_sd']):.3f}" for k in ("macro_f1","uar","accuracy")]
        rows.append([r["benchmark"],"MFCC" if r["model"]=="mfcc" else "WavLM",r["test_clips"],*cells])
    table(doc,rows,[.267,.105,.078,.183,.183,.184])


def clip_table(doc):
    with (OUT/"metrics/anonymous_clip_examples.csv").open(encoding="utf-8") as f:
        records=list(csv.DictReader(f))
    rows=[["Language","Reference","Prediction","Neutral","Happy","Sad","Angry"]]
    rows += [[r["language"].title(),r["reference"].title(),r["prediction"].title(),
              *[f"{float(r[label]):.3f}" for label in ("neutral","happy","sad","angry")]] for r in records]
    table(doc,rows,[.18,.16,.16,.125,.125,.125,.125])


def toc(doc):
    for idx,(page,title) in enumerate(CONTENTS,1):
        p=doc.add_paragraph()
        p.paragraph_format.space_after=Pt(8)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(6.66),WD_TAB_ALIGNMENT.RIGHT,WD_TAB_LEADER.DOTS)
        link=OxmlElement("w:hyperlink")
        link.set(qn("w:anchor"),f"section_{idx}")
        run=style_run(p.add_run(title),11)
        link.append(run._r)
        p._p.append(link)
        style_run(p.add_run(f"\t{page}"),11)


def heading(doc, title, page, first):
    p=doc.add_paragraph(style="Title" if page==1 else "Heading 1")
    style_run(p.add_run(title))
    if first and page>1:
        p.paragraph_format.page_break_before=True
    if page==1:
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before=Pt(142)
        p.paragraph_format.space_after=Pt(22)
    elif page==2 and first:
        p.paragraph_format.space_before=Pt(58)
        p.paragraph_format.space_after=Pt(18)
    for idx,(target,name) in enumerate(CONTENTS,1):
        if (page,title)==(target,name):
            start=OxmlElement("w:bookmarkStart")
            end=OxmlElement("w:bookmarkEnd")
            start.set(qn("w:name"),f"section_{idx}")
            for element in (start,end):
                element.set(qn("w:id"),str(idx))
            p._p.insert(1,start)
            p._p.append(end)
    return p


def build(reference):
    if hashlib.sha256(reference.read_bytes()).hexdigest()!=REFERENCE_SHA:
        raise ValueError("Academic reference differs from the inspected format")
    doc=Document(reference)
    body=doc._element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)
    props=doc.core_properties
    props.author="VoxNadi"
    props.last_modified_by="VoxNadi"
    props.title="VoxNadi Conversation Analysis"
    props.subject="M Tech Data Science Project Phase I Report"
    props.comments=""
    footer=doc.sections[0].footer.paragraphs[0]
    footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    fld=OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"),"PAGE")
    fld.append(style_run(footer.add_run("1"),9)._r)
    footer._p.append(fld)
    settings=doc.settings.element
    upd=settings.find(qn("w:updateFields"))
    if upd is None:
        upd=OxmlElement("w:updateFields")
        settings.append(upd)
    upd.set(qn("w:val"),"true")

    source=(OUT/"report_source.md").read_text(encoding="utf-8")
    pages=re.split(r"<!-- PAGE (\d+) -->",source)
    assert pages[0].strip()=="" and [int(n) for n in pages[1::2]]==list(range(1,22))
    for number, text in zip(pages[1::2],pages[2::2]):
        page=int(number)
        for i, block in enumerate(re.split(r"\n\s*\n",text.strip())):
            if block.startswith("# "):
                heading(doc,block[2:],page,i==0)
            elif block.startswith("## "):
                h=doc.add_paragraph(style="Heading 2")
                h.paragraph_format.space_after=Pt(3)
                style_run(h.add_run(block[3:]),11,bold=True)
            elif block=="{{TOC}}":
                toc(doc)
            elif block=="{{BENCHMARK_TABLE}}":
                benchmark_table(doc)
            elif block=="{{CLIP_TABLE}}":
                clip_table(doc)
            elif (match:=re.fullmatch(r"\{\{FIG:([^:]+):([.0-9]+)\}\}",block)):
                p=doc.add_paragraph()
                p.alignment=WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next=True
                pic=p.add_run().add_picture(str(OUT/"figures"/match[1]),width=Inches(float(match[2])))
                pic._inline.docPr.set("descr",match[1].removesuffix(".png").replace("_"," ").title())
            elif block.startswith("|"):
                cells=[[c.strip() for c in line.strip().strip("|").split("|")] for line in block.splitlines()]
                table(doc,[cells[0],*cells[2:]],{3:[.24,.37,.39],4:[.31,.23,.23,.23]}.get(len(cells[0])))
            elif block.startswith("- "):
                for line in block.splitlines():
                    doc.add_paragraph(plain(line[2:]),style="List Bullet")
            elif re.match(r"\d+\. ",block):
                for line in block.splitlines():
                    p=doc.add_paragraph(line)
                    p.paragraph_format.left_indent=Inches(.21)
                    p.paragraph_format.first_line_indent=Inches(-.21)
            elif re.match(r"(Figure|Table) [A0-9]",block):
                p=doc.add_paragraph()
                p.paragraph_format.space_after=Pt(10)
                style_run(p.add_run(block),9.5,italic=True)
            elif page==20:
                p=doc.add_paragraph()
                p.paragraph_format.left_indent=Inches(.31)
                p.paragraph_format.first_line_indent=Inches(-.31)
                p.paragraph_format.keep_together=True
                style_run(p.add_run(block),10.5)
            else:
                p=doc.add_paragraph(plain(block))
                if page==1:
                    p.alignment=WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.space_after=Pt(11)
                    if i==1:
                        p.runs[0].bold=True
                if page==2:
                    p.paragraph_format.space_after=Pt(13)
    target=OUT/"VoxNadi_Phase_I_Report.docx"
    doc.save(target)
    # Retain the reference's original serialization for parts untouched by the
    # report. python-docx can reserialize styles and relationships without edits.
    editable={"[Content_Types].xml","word/document.xml","word/_rels/document.xml.rels",
              "word/settings.xml","docProps/core.xml"}
    buffer=BytesIO()
    with ZipFile(reference) as original, ZipFile(target) as generated, ZipFile(buffer,"w") as output:
        retained=set(original.namelist())-editable
        if not retained.issubset(generated.namelist()):
            raise ValueError("The copied document is missing reference parts")
        for info in generated.infolist():
            data=original.read(info.filename) if info.filename in retained else generated.read(info.filename)
            output.writestr(info,data)
    target.write_bytes(buffer.getvalue())
    print(target)


if __name__=="__main__":
    build(Path(sys.argv[1]))
