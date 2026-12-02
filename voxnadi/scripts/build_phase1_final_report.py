"""Build the final VoxNadi Phase I report with separate front-matter pagination."""
import csv
import hashlib
import re
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/thesis/handover/phase1-final"
TEMPLATE_HASH = "975cc1fe25f25d89bbd587974e7dd9d6b7b49f4812f9d004155b027aef4d110e"
WIDTH = 6.24
FLOAT = re.compile(r"(Figure|Table) ([A-Z0-9]+(?:\.[0-9]+)?)\. (.+)")
FLOAT_TITLES = {
    "Figure 3.1":"VoxNadi system architecture",
    "Figure 3.2":"Vocal expression decision flow",
    "Figure 4.1":"VoxNadi playback and frequency spectrum",
    "Figure 5.1":"Macro F1 by corpus and architecture",
    "Figure 5.2":"English WavLM learning curves",
    "Figure 5.3":"Hindi held-out confusion matrix",
    "Figure 5.4":"Gujarati held-out confusion matrix",
    "Figure 5.5":"Public conversation timeline",
    "Figure B.1":"Hindi training and validation history",
    "Figure B.2":"Gujarati training and validation history",
    "Table 2.1":"Research gaps and design choices",
    "Table 3.1":"Dataset counts by partition",
    "Table 3.2":"Classifier inputs and architecture",
    "Table 3.3":"Conversation scoring plan",
    "Table 4.1":"Recorded progress",
    "Table 5.1":"Held-out clip benchmark results",
    "Table 5.2":"English validation replay",
    "Table 6.1":"Pilot collection and scoring sequence",
    "Table A.1":"Example Hindi and Gujarati decisions",
}


def xml(tag, **attrs):
    element = OxmlElement("w:" + tag)
    for key,value in attrs.items():
        element.set(qn("w:"+key), str(value))
    return element


def run_style(run, size=12, bold=False, italic=False):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor(0,0,0)
    run.bold = bold
    run.italic = italic
    return run


def rich(p, text, size=12, bold=False, italic=False):
    for i,part in enumerate(re.split(r"\*\*(.*?)\*\*",text)):
        if part:
            run_style(p.add_run(part),size,bold or i%2==1,italic)


def bookmark(p, name, ids):
    ident = len(ids) + 1
    assert name not in ids, name
    ids.add(name)
    start=xml("bookmarkStart",name=name,id=ident)
    if p._p.pPr is None:
        p._p.insert(0,start)
    else:
        p._p.insert(1,start)
    p._p.append(xml("bookmarkEnd",id=ident))


def page_label(n):
    return ("i","ii","iii","iv","v","vi","vii")[n-1] if n < 8 else str(n-7)


def anchor_for_float(kind, number):
    return f"{kind.lower()}_{number.replace('.','_')}"


def setup_section(section, front):
    section.page_width, section.page_height = Mm(210), Mm(297)
    section.top_margin = section.bottom_margin = Mm(25.4)
    section.left_margin = section.right_margin = Mm(25.4)
    section.footer_distance = Mm(12.7)
    section.header_distance = Mm(12.7)
    section.different_first_page_header_footer = front
    section.footer.is_linked_to_previous = False
    if front:
        section.first_page_footer.is_linked_to_previous = False
    sect=section._sectPr
    old=sect.find(qn("w:pgNumType"))
    if old is not None:
        sect.remove(old)
    number=xml("pgNumType",fmt="lowerRoman" if front else "decimal",start=1)
    cols=sect.find(qn("w:cols"))
    sect.insert(sect.index(cols),number) if cols is not None else sect.append(number)
    p=section.footer.paragraphs[0]
    p.clear()
    p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    page=xml("fldSimple",instr="PAGE")
    page.append(run_style(p.add_run("i" if front else "1"),10)._r)
    p._p.append(page)


def paragraph(doc, text, size=12, before=0, after=6, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
              style=None, bold=False, italic=False, keep=False, line=1.15):
    p=doc.add_paragraph(style=style)
    fmt=p.paragraph_format
    p.alignment=align
    fmt.space_before,fmt.space_after=Pt(before),Pt(after)
    fmt.line_spacing=line
    if keep:
        fmt.keep_with_next=True
    rich(p,text,size,bold,italic)
    return p


def table(doc, rows, fractions=None, numeric=False):
    ncol=len(rows[0])
    assert all(len(r)==ncol for r in rows)
    fractions=fractions or [1/ncol]*ncol
    tbl=doc.add_table(rows=0,cols=ncol)
    tbl.style="Table Grid"
    tbl.alignment=WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit=False
    for i,w in enumerate(fractions):
        tbl.columns[i].width=Inches(WIDTH*w)
    for i,row in enumerate(rows):
        target=tbl.add_row()
        props=target._tr.get_or_add_trPr()
        props.append(xml("cantSplit"))
        if i==0:
            props.append(xml("tblHeader"))
        for j,(cell,value,w) in enumerate(zip(target.cells,row,fractions)):
            cell.width=Inches(WIDTH*w)
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p=cell.paragraphs[0]
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER if numeric and j>0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before=Pt(3.5)
            p.paragraph_format.space_after=Pt(3.5)
            p.paragraph_format.line_spacing=1.04
            rich(p,value,10.5,i==0)
            if i==0:
                cell._tc.get_or_add_tcPr().append(xml("shd",fill="E8EFF5"))
    borders=xml("tblBorders")
    for edge in ("top","left","bottom","right","insideH","insideV"):
        borders.append(xml(edge,val="single",sz=4,color="D9D9D9"))
    tbl._tbl.tblPr.append(borders)
    return tbl


def signature_lines(doc):
    tbl=doc.add_table(rows=1,cols=2)
    tbl.alignment=WD_TABLE_ALIGNMENT.CENTER
    for i,text in enumerate(("Student signature","Supervisor signature")):
        p=tbl.cell(0,i).paragraphs[0]
        p.paragraph_format.space_before=Pt(16)
        p.paragraph_format.space_after=Pt(14)
        rich(p,"__________________________\n"+text,12)


def read_benchmark_rows():
    with (OUT/"metrics/benchmark_comparison.csv").open(encoding="utf-8") as f:
        data=list(csv.DictReader(f))
    return [["Benchmark","Model","Clips","Macro F1","UAR","Accuracy"]]+[
        [r["benchmark"],"MFCC" if r["model"]=="mfcc" else "WavLM",r["test_clips"],
         *[f"{float(r[k+'_mean']):.3f} ± {float(r[k+'_sd']):.3f}" for k in ("macro_f1","uar","accuracy")]] for r in data
    ]


def read_example_rows():
    with (OUT/"metrics/anonymous_clip_examples.csv").open(encoding="utf-8") as f:
        data=list(csv.DictReader(f))
    return [["Language","Reference","Prediction","Neutral","Happy","Sad","Angry"]]+[
        [r["language"].title(),r["reference"].title(),r["prediction"].title(),
         *[f"{float(r[k]):.3f}" for k in ("neutral","happy","sad","angry")]] for r in data
    ]


def index_entries(doc, entries):
    for title,n,name in entries:
        p=paragraph(doc,"",after=6,align=WD_ALIGN_PARAGRAPH.LEFT,line=1.06)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(WIDTH),WD_TAB_ALIGNMENT.RIGHT,WD_TAB_LEADER.DOTS)
        link=xml("hyperlink",anchor=name)
        link.append(run_style(p.add_run(title),12)._r)
        p._p.append(link)
        run_style(p.add_run("\t"+page_label(n)),12)


def source_pages():
    data=(OUT/"report_source.md").read_text(encoding="utf-8")
    chunks=re.split(r"<!-- PAGE (\d+) -->",data)
    pages={int(n):re.split(r"\n\s*\n",b.strip()) for n,b in zip(chunks[1::2],chunks[2::2])}
    assert list(pages)==list(range(1,30))
    return pages


def build(reference):
    if hashlib.sha256(reference.read_bytes()).hexdigest()!=TEMPLATE_HASH:
        raise ValueError("The academic section outline differs from the reviewed copy")
    pages=source_pages()
    toc=[]
    floats={"Figure":[],"Table":[]}
    for n,blocks in pages.items():
        if n in (2,3,4,6,7,8,10,12,17,19,24,26,27,28,29):
            assert blocks[0].startswith("# ")
            toc.append((blocks[0][2:],n,f"section_{n}"))
        for b in blocks:
            m=FLOAT.fullmatch(b)
            if m:
                kind,num,_=m.groups()
                key=f"{kind} {num}"
                floats[kind].append((f"{key} {FLOAT_TITLES[key]}",n,anchor_for_float(kind,num)))
    doc=Document(reference)
    for child in list(doc._element.body):
        if child.tag!=qn("w:sectPr"):
            doc._element.body.remove(child)
    doc.core_properties.title="VoxNadi Conversation Analysis and Vocal Expression Recognition"
    doc.core_properties.subject="M Tech Data Science Project Phase I Report"
    doc.core_properties.author=""
    doc.core_properties.last_modified_by=""
    doc.core_properties.comments=""
    settings=doc.settings.element
    field=settings.find(qn("w:updateFields"))
    if field is None:
        settings.append(xml("updateFields",val="true"))
    else:
        field.set(qn("w:val"),"true")
    setup_section(doc.sections[0],front=True)
    anchors=set()
    for n,blocks in pages.items():
        if n==8:
            setup_section(doc.add_section(WD_SECTION_START.NEW_PAGE),front=False)
        first=True
        skip_next=False
        previous_table=False
        for j,b in enumerate(blocks):
            if skip_next:
                skip_next=False
                continue
            p=None
            table_block=b.startswith("|") or b in ("{{BENCHMARK_TABLE}}","{{CLIP_TABLE}}")
            if table_block and j+1<len(blocks) and blocks[j+1].startswith("Table "):
                txt=blocks[j+1]
                m=FLOAT.fullmatch(txt)
                cap=paragraph(doc,txt,10.5,before=6,after=4,align=WD_ALIGN_PARAGRAPH.CENTER,keep=True,line=1.05)
                bookmark(cap,anchor_for_float(m[1],m[2]),anchors)
                skip_next=True
            if b.startswith("# "):
                name=b[2:]
                h=paragraph(doc,name if n==1 else name.upper(),18 if n==1 else 16,before=26 if n==1 else 0,
                            after=15,align=WD_ALIGN_PARAGRAPH.CENTER,style="Title" if n==1 else "Heading 1",
                            bold=True,keep=True,line=1.10)
                if any(k==n for _,k,_ in toc):
                    bookmark(h,f"section_{n}",anchors)
                p=h
            elif b.startswith("## "):
                p=paragraph(doc,b[3:],14,before=7 if not first else 0,after=5,
                            align=WD_ALIGN_PARAGRAPH.LEFT,style="Heading 2",bold=True,keep=True,line=1.10)
            elif b=="{{TOC}}":
                index_entries(doc,toc)
            elif b in ("{{FIGURE_LIST}}","{{TABLE_LIST}}"):
                index_entries(doc,floats["Figure" if b=="{{FIGURE_LIST}}" else "Table"])
            elif b=="{{SIGNATURES}}":
                signature_lines(doc)
            elif b=="{{BENCHMARK_TABLE}}":
                table(doc,read_benchmark_rows(),[.246,.115,.077,.187,.187,.188],numeric=True)
            elif b=="{{CLIP_TABLE}}":
                table(doc,read_example_rows(),[.168,.146,.161,.132,.131,.132,.13],numeric=True)
            elif b.startswith("|"):
                rows=[[c.strip() for c in ln.strip().strip("|").split("|")] for ln in b.splitlines()]
                parts={2:[.47,.53],3:[.236,.374,.39],4:[.32,.23,.23,.22]}.get(len(rows[0]))
                if n==7:
                    parts=[.112,.388,.112,.388]
                table(doc,[rows[0],*rows[2:]],parts,numeric=n in (12,15,20))
            elif (m:=re.fullmatch(r"\{\{FIG:([^:]+):([.0-9]+)\}\}",b)):
                p=paragraph(doc,"",before=4,after=2,align=WD_ALIGN_PARAGRAPH.CENTER,keep=True,line=1.0)
                pic=p.add_run().add_picture(str(OUT/"figures"/m[1]),width=Inches(float(m[2])))
                pic._inline.docPr.set("descr",Path(m[1]).stem.replace("_"," "))
            elif (m:=FLOAT.fullmatch(b)):
                p=paragraph(doc,b,10.5,after=8,align=WD_ALIGN_PARAGRAPH.CENTER,line=1.05)
                bookmark(p,anchor_for_float(m[1],m[2]),anchors)
            elif b.startswith("- ") or re.match(r"\d+\. ",b):
                for i,ln in enumerate(b.splitlines()):
                    if ln.startswith("- "):
                        p=paragraph(doc,ln[2:],after=4,style="List Bullet")
                    else:
                        p=paragraph(doc,ln,after=4)
                        p.paragraph_format.left_indent=Inches(.20)
                        p.paragraph_format.first_line_indent=Inches(-.20)
                    if i==0 and first and n not in (1,8):
                        p.paragraph_format.page_break_before=True
            elif n==1:
                group_gap=15 if b.startswith(("**Submitted by", "**Under the guidance of", "Department:", "Course code:")) else 0
                p=paragraph(doc,b,16 if j==1 else 12,before=group_gap,after=11 if j in (1,2,3) else 7,
                            align=WD_ALIGN_PARAGRAPH.CENTER,bold=j in (1,2,3),line=1.12)
            elif n==2:
                p=paragraph(doc,b,after=10,align=WD_ALIGN_PARAGRAPH.LEFT)
            elif n==26:
                p=paragraph(doc,b,10.5,after=6,align=WD_ALIGN_PARAGRAPH.LEFT,line=1.08)
                p.paragraph_format.left_indent=Inches(.27)
                p.paragraph_format.first_line_indent=Inches(-.27)
                p.paragraph_format.keep_together=True
            else:
                p=paragraph(doc,b)
            if p is not None and previous_table:
                before=p.paragraph_format.space_before
                if before is None or before < Pt(7):
                    p.paragraph_format.space_before=Pt(7)
            if first:
                if n not in (1,8):
                    assert p is not None
                    p.paragraph_format.page_break_before=True
                first=False
            previous_table=table_block or b=="{{SIGNATURES}}"
    assert all(name in anchors for _,_,name in toc+floats["Figure"]+floats["Table"])
    target=OUT/"VoxNadi_Phase_I_Final.docx"
    doc.save(target)
    # Retain the original non-layout parts byte for byte.
    editable={"[Content_Types].xml","word/document.xml","word/_rels/document.xml.rels",
              "word/settings.xml","docProps/core.xml"}
    buf=BytesIO()
    with ZipFile(reference) as old, ZipFile(target) as new, ZipFile(buf,"w") as final:
        preserved=set(old.namelist())-editable
        assert preserved.issubset(new.namelist())
        for part in new.infolist():
            final.writestr(part,old.read(part.filename) if part.filename in preserved else new.read(part.filename))
    target.write_bytes(buf.getvalue())
    print(target)


if __name__=="__main__":
    build(Path(sys.argv[1]))
