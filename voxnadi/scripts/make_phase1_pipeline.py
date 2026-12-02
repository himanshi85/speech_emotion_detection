"""Export the shared pipeline as an editable draw.io file and SVG."""
from pathlib import Path
import json
from lxml import etree as E

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/thesis/report-build-20261201-v3'
nodes=[('input',300,15,300,48,['Audio input','Upload or microphone']),('prep',300,85,300,48,['Audio preprocessing','Mono, 16 kHz']),('vad',300,155,300,48,['Silero VAD','Speech and non-speech']),('segments',300,225,300,48,['Speech segmentation','Eligible audio windows']),('speaker',10,340,210,65,['Speaker diarization','Anonymous activity']),('asr',235,340,210,65,['Transcription','Faster Whisper']),('emotion',460,340,210,65,['Emotion recognition','Trained classifier']),('behaviour',685,340,210,65,['Acoustic behaviour','Pitch, energy, intervals']),('output',175,485,550,60,['Reconciled analysis','Playback, transcript, speakers, expression and exports'])]
edges=[('input','prep'),('prep','vad'),('vad','segments')]+[('segments',k) for k in ['speaker','asr','emotion','behaviour']]+[(k,'output') for k in ['speaker','asr','emotion','behaviour']]
mx=E.Element('mxfile',host='app.diagrams.net');diagram=E.SubElement(mx,'diagram',name='Conversation analysis');model=E.SubElement(diagram,'mxGraphModel',dx='900',dy='570',grid='1',page='1',pageWidth='900',pageHeight='570');root=E.SubElement(model,'root');E.SubElement(root,'mxCell',id='0');E.SubElement(root,'mxCell',id='1',parent='0')
for id,x,y,w,h,labels in nodes:
 c=E.SubElement(root,'mxCell',id=id,value='\n'.join(labels),style='rounded=0;whiteSpace=wrap;html=0;fillColor=#FFF0D9;strokeColor=#D9A24A;fontFamily=Arial;fontSize=19;',vertex='1',parent='1');E.SubElement(c,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),**{'as':'geometry'})
for i,(a,b) in enumerate(edges):
 c=E.SubElement(root,'mxCell',id='e'+str(i),style='edgeStyle=orthogonalEdgeStyle;rounded=0;endArrow=block;strokeColor=#79512B;',edge='1',parent='1',source=a,target=b);E.SubElement(c,'mxGeometry',relative='1',**{'as':'geometry'})
(OUT/'diagrams/conversation_pipeline.drawio').write_bytes(E.tostring(mx,xml_declaration=True,encoding='UTF-8',pretty_print=True))
svg=E.Element('svg',xmlns='http://www.w3.org/2000/svg',width='1800',height='1140',viewBox='0 0 900 570')
defs=E.SubElement(svg,'defs');m=E.SubElement(defs,'marker',id='arrow',markerWidth='8',markerHeight='8',refX='7',refY='4',orient='auto');E.SubElement(m,'path',d='M0,0 L8,4 L0,8 Z',fill='#79512B')
E.SubElement(svg,'rect',width='900',height='570',fill='white')
def line(d,arrow=False):E.SubElement(svg,'path',d=d,fill='none',stroke='#79512B',**{'stroke-width':'1.7',**({'marker-end':'url(#arrow)'} if arrow else {})})
for ya,yb in [(63,85),(133,155),(203,225)]:line(f'M450,{ya} V{yb-3}',True)
line('M450,273 V307 H115');line('M450,307 H790')
for x in [115,340,565,790]:line(f'M{x},307 V337',True);line(f'M{x},405 V446')
line('M115,446 H790');line('M450,446 V482',True)
for id,x,y,w,h,labels in nodes:
 E.SubElement(svg,'rect',x=str(x),y=str(y),width=str(w),height=str(h),fill='#FFF0D9',stroke='#D9A24A',**{'stroke-width':'1.5'})
 size=18 if id not in ['output'] else 18
 for j,label in enumerate(labels):
  t=E.SubElement(svg,'text',x=str(x+w/2),y=str(y+h/2+(j-.5)*22+6),fill='#222222',**{'font-family':'Arial','font-size':str(size),'text-anchor':'middle'});t.text=label
(OUT/'figures/presentation_pipeline.svg').write_bytes(E.tostring(svg,xml_declaration=True,encoding='UTF-8'))
(OUT/'diagrams/pipeline.json').write_text(json.dumps({'nodes':nodes,'edges':edges},indent=2)+'\n')
print('Editable draw.io and SVG pipeline written')
