"""Set verified cached page references and native Word navigation fields.

Patches only document.xml/settings.xml/app.xml after the report is rendered.
The original institutional template and preserved package parts stay intact.
"""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import argparse
import hashlib
import json
import re
import unicodedata
from lxml import etree as E
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/thesis/report-build-20261201-v3'
W='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
def norm(t):return ''.join(c for c in unicodedata.normalize('NFKC',t).casefold() if c.isalnum())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def eq(lines,title):return any(norm(' '.join(lines[s:s+n]))==norm(title) for s in range(len(lines)) for n in range(1,5))
def field_run(kind,text=None):
    r=E.Element(W+'r')
    if kind=='instr':q=E.SubElement(r,W+'instrText');q.set('{http://www.w3.org/XML/1998/namespace}space','preserve');q.text=text
    else:q=E.SubElement(r,W+'fldChar');q.set(W+'fldCharType',kind)
    return r

def main():
    ap=argparse.ArgumentParser();ap.add_argument('pdf',type=Path);ap.add_argument('--check',action='store_true');args=ap.parse_args()
    docx=OUT/'VoxNadi_MTech_Phase_I_Report_v3.docx'
    nav=json.loads((OUT/'navigation.json').read_text());pdf=PdfReader(args.pdf)
    lines=[[s.strip() for s in p.extract_text().splitlines() if s.strip()] for p in pdf.pages]
    body=next(i for i,ls in enumerate(lines) if eq(ls,'CHAPTER 1: INTRODUCTION'))
    targets={};receipt=[]
    for e in nav['entries']:
        matches=[i for i,ls in enumerate(lines) if i>=body and eq(ls,e['title'])]
        assert matches,e['title']
        assert len(matches)==1 or e['title']=='References',(e['title'],matches)
        targets[e['anchor']]=str(matches[0]-body+1)
        receipt.append({**e,'pdf_page':matches[0]+1,'actual_page_label':targets[e['anchor']]})
    with ZipFile(docx) as z:
        tree=E.fromstring(z.read('word/document.xml'));seen={};groups={'C':[],'F':[],'T':[]};type_for={}
        for link in tree.iter(W+'hyperlink'):
            target=link.get(W+'anchor')
            if target not in targets:continue
            paragraph=link.getparent();entry=next(e for e in nav['entries'] if e['anchor']==target)
            group='F' if entry['title'].startswith('Figure ') else 'T' if re.match(r'Table [A-Z0-9]+\.',entry['title']) else 'C'
            groups[group].append(paragraph);type_for[target]=group
            sibling=link.getnext()
            if sibling is not None and sibling.tag==W+'r' and sibling.find(W+'tab') is not None and sibling.find(W+'t') is not None:
                if args.check:raise AssertionError('Expected Word PAGEREF field')
                paragraph.remove(sibling)
                tr=E.Element(W+'r');E.SubElement(tr,W+'tab');paragraph.insert(paragraph.index(link)+1,tr)
                field=E.Element(W+'fldSimple');field.set(W+'instr',f' PAGEREF {target} \\h ')
                rr=E.SubElement(field,W+'r');pr=E.SubElement(rr,W+'rPr');E.SubElement(pr,W+'rFonts').set(W+'ascii','Times New Roman');E.SubElement(pr,W+'sz').set(W+'val','24');E.SubElement(rr,W+'t').text=targets[target]
                paragraph.insert(paragraph.index(tr)+1,field)
            else:
                field=paragraph.find(W+'fldSimple');assert field is not None
                text=field.find('.//'+W+'t')
                if args.check:assert text.text==targets[target],(entry['title'],text.text,targets[target])
                else:text.text=targets[target]
            seen[target]=seen.get(target,0)+1
        assert set(seen)==set(targets) and all(n==1 for n in seen.values())
        if not args.check:
            for bm in list(tree.iter(W+'bookmarkStart')):
                target=bm.get(W+'name')
                if target not in type_for:continue
                paragraph=bm.getparent()
                # Hidden TC fields let Word regenerate each navigation list.
                if any(' TC ' in (n.text or '') for n in paragraph.iter(W+'instrText')):continue
                title=next(e['title'] for e in nav['entries'] if e['anchor']==target)
                instr=field_run('instr',f' TC "{title}" \\f {type_for[target]} \\l 1 ')
                for run in [field_run('begin'),instr,field_run('end')]:
                    rp=E.Element(W+'rPr');rp.insert(0,E.Element(W+'vanish'));run.insert(0,rp);paragraph.append(run)
            for group,paragraphs in groups.items():
                if not paragraphs:continue
                first,last=paragraphs[0],paragraphs[-1]
                if any(' TOC ' in (x.text or '') for x in first.iter(W+'instrText')):continue
                insert=1 if first.find(W+'pPr') is not None else 0
                for off,r in enumerate([field_run('begin'),field_run('instr',f' TOC \\f {group} \\h \\z '),field_run('separate')]):first.insert(insert+off,r)
                last.append(field_run('end'))
            app=E.fromstring(z.read('docProps/app.xml'));pg=app.find('{http://schemas.openxmlformats.org/officeDocument/2006/extended-properties}Pages')
            if pg is not None:pg.text=str(len(pdf.pages))
            changes={'word/document.xml':E.tostring(tree,xml_declaration=True,encoding='UTF-8',standalone=True),'docProps/app.xml':E.tostring(app,xml_declaration=True,encoding='UTF-8',standalone=True)}
            buf=BytesIO()
            with ZipFile(buf,'w') as out:
                for part in z.infolist():out.writestr(part,changes.get(part.filename,z.read(part.filename)))
        else:
            assert len([x for x in tree.iter(W+'instrText') if ' TOC ' in (x.text or '')])==3
            assert len([x for x in tree.iter(W+'instrText') if ' TC ' in (x.text or '')])==len(targets)
    if not args.check:docx.write_bytes(buf.getvalue())
    report={'mode':'verified_after_render' if args.check else 'fields_patched_rerender_required','entries':receipt,'pdf_pages':len(pdf.pages),'body_first_pdf_page':body+1,'docx_sha256':sha(docx),'pdf_sha256':sha(args.pdf),'native_lists':3,'cached_page_references':len(targets)}
    (OUT/('navigation_verified.json' if args.check else 'navigation_field_patch.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='entries'}))

if __name__=='__main__':main()
