"""Add native body slide-number fields to the authored presentation."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import re
from lxml import etree as E

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/thesis/report-build-20261201-v3/presentation-build'
P='http://schemas.openxmlformats.org/presentationml/2006/main'
A='http://schemas.openxmlformats.org/drawingml/2006/main'
data=BytesIO()
with ZipFile(OUT/'candidate.pptx') as z,ZipFile(data,'w') as out:
    for part in z.infolist():
        value=z.read(part.filename)
        m=re.fullmatch(r'ppt/slides/slide(\d+)\.xml',part.filename)
        if m:
            x=E.fromstring(value)
            # Artifact Tool exports the requested table sizes but omits the
            # explicit Latin family on cell runs. Retain Arial in the file.
            for cell in x.iter('{'+A+'}tc'):
                cp=cell.find('{'+A+'}tcPr')
                if cp is not None:
                    for attr in ['marT','marB']:cp.set(attr,'22860')
                    for attr in ['marL','marR']:cp.set(attr,'60960')
                for rp in cell.iter('{'+A+'}rPr'):
                    latin=rp.find('{'+A+'}latin')
                    if latin is None:latin=E.SubElement(rp,'{'+A+'}latin')
                    latin.set('typeface','Arial')
        if m and 1<int(m[1])<21:
            n=int(m[1]);tree=x.find('{'+P+'}cSld/{'+P+'}spTree')
            ids=[int(a.get('id')) for a in x.iter('{'+P+'}cNvPr')]
            sp=E.SubElement(tree,'{'+P+'}sp');nv=E.SubElement(sp,'{'+P+'}nvSpPr');E.SubElement(nv,'{'+P+'}cNvPr',id=str(max(ids)+1),name='Slide number');E.SubElement(nv,'{'+P+'}cNvSpPr',txBox='1');E.SubElement(nv,'{'+P+'}nvPr')
            pr=E.SubElement(sp,'{'+P+'}spPr');xf=E.SubElement(pr,'{'+A+'}xfrm');E.SubElement(xf,'{'+A+'}off',x='11620500',y='6477000');E.SubElement(xf,'{'+A+'}ext',cx='285750',cy='190500');g=E.SubElement(pr,'{'+A+'}prstGeom',prst='rect');E.SubElement(g,'{'+A+'}avLst');E.SubElement(pr,'{'+A+'}noFill')
            tb=E.SubElement(sp,'{'+P+'}txBody');E.SubElement(tb,'{'+A+'}bodyPr',lIns='0',rIns='0',tIns='0',bIns='0');E.SubElement(tb,'{'+A+'}lstStyle');pp=E.SubElement(tb,'{'+A+'}p');E.SubElement(pp,'{'+A+'}pPr',algn='r')
            fld=E.SubElement(pp,'{'+A+'}fld',id='{00000000-0000-0000-0000-'+f'{n:012d}'+'}',type='slidenum');rp=E.SubElement(fld,'{'+A+'}rPr',lang='en-US',sz='1000');fill=E.SubElement(rp,'{'+A+'}solidFill');E.SubElement(fill,'{'+A+'}srgbClr',val='60646A');E.SubElement(rp,'{'+A+'}latin',typeface='Arial');E.SubElement(fld,'{'+A+'}t').text=str(n)
        if m:value=E.tostring(x,xml_declaration=True,encoding='UTF-8',standalone=True)
        out.writestr(part,value)
(OUT/'candidate-folios.pptx').write_bytes(data.getvalue())
print('Native body slide fields added')
