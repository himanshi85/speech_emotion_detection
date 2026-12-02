"""Create original editable diagrams in the diagrams.net mxfile format."""
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring

OUT = Path(__file__).resolve().parents[1] / "artifacts/thesis/handover/phase1-final/diagrams"
BLUE = ("#EDF3FA", "#54779B")
TEAL = ("#E7F5F2", "#438B81")
AMBER = ("#FFF6DF", "#A87620")
GRAY = ("#F2F4F6", "#728194")


def page(file, ident, name, width, height):
    diagram = SubElement(file, "diagram", id=ident, name=name)
    model = SubElement(diagram, "mxGraphModel", page="1", pageScale="1", grid="1", gridSize="10",
                       guides="1", pageWidth=str(width), pageHeight=str(height),
                       background="#FFFFFF", arrows="1", connect="1", tooltips="1")
    graph = SubElement(model, "root")
    SubElement(graph, "mxCell", id="0")
    SubElement(graph, "mxCell", id="1", parent="0")
    return graph


def box(root, ident, value, x, y, w, h, palette=BLUE, diamond=False):
    fill, stroke = palette
    shape = "rhombus;" if diamond else "rounded=1;arcSize=12;"
    style = (f"{shape}whiteSpace=wrap;html=0;align=center;verticalAlign=middle;spacing=6;"
             f"fontFamily=Arial;fontSize=19;fontColor=#16283C;fillColor={fill};strokeColor={stroke};strokeWidth=2;")
    n = SubElement(root, "mxCell", id=ident, value=value, style=style, vertex="1", parent="1")
    SubElement(n, "mxGeometry", {"x":str(x), "y":str(y), "width":str(w), "height":str(h), "as":"geometry"})


def line(root, ident, start, end, value="", sides=("1;0.5","0;0.5")):
    out_x, out_y = sides[0].split(";")
    in_x, in_y = sides[1].split(";")
    style = ("edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=0;"
             "endArrow=block;endFill=1;strokeWidth=2;strokeColor=#456987;fontColor=#16283C;"
             f"fontSize=17;labelBackgroundColor=#FFFFFF;exitX={out_x};exitY={out_y};"
             f"entryX={in_x};entryY={in_y};exitPerimeter=1;entryPerimeter=1;")
    e=SubElement(root,"mxCell",id=ident,source=start,target=end,value=value,edge="1",parent="1",style=style)
    SubElement(e,"mxGeometry",{"relative":"1","as":"geometry"})


def architecture(file):
    graph = page(file, "pipeline", "System architecture", 1100, 520)
    boxes = [
        ("input","Audio upload or microphone\nLanguage selection",25,30,BLUE),
        ("pcm","16 kHz mono audio\nShared sample clock",390,30,BLUE),
        ("vad","Speech detection\nSilero VAD",755,30,BLUE),
        ("speaker","Speaker intervals and overlap\nNemotron diarization",755,180,BLUE),
        ("ser","Vocal expression estimate\nFrozen WavLM + trained head",390,180,TEAL),
        ("acoustic","Pitch and signal level\nIndependent acoustic measures",25,180,TEAL),
        ("asr","Transcript and timestamps\nFaster Whisper",25,330,BLUE),
        ("final","Final reconciliation\nPlayback and aligned tracks",390,330,GRAY),
        ("export","Saved analysis\nHTML report, JSON, CSV, figures",755,330,GRAY),
    ]
    for name,text,x,y,color in boxes:
        box(graph,name,text,x,y,300,82,color)
    right=("1;0.5","0;0.5")
    left=("0;0.5","1;0.5")
    down=("0.5;1","0.5;0")
    for i,(a,b,sides) in enumerate([
        ("input","pcm",right),("pcm","vad",right),("vad","speaker",down),
        ("speaker","ser",left),("ser","acoustic",left),("acoustic","asr",down),
        ("asr","final",right),("final","export",right)]):
        line(graph,f"path{i}",a,b,sides=sides)


def decisions(file):
    graph = page(file, "decision", "Emotion decision flow", 1220, 560)
    box(graph,"window","Speech-aware window\nUp to 3 seconds",30,37,235,84)
    box(graph,"eligible","Eligible\naudio?",338,17,192,124,GRAY,diamond=True)
    box(graph,"score","WavLM and trained head\nFour softmax scores",605,37,265,84,TEAL)
    box(graph,"combine","Speaker context and\ntimeline reconciliation",935,37,260,84,TEAL)
    box(graph,"insufficient","Insufficient evidence",310,232,247,72,AMBER)
    box(graph,"threshold","Largest score\nat least 0.45?",962,206,205,125,GRAY,diamond=True)
    box(graph,"unknown","Unknown\nEvidence present, low score",638,233,265,72,AMBER)
    box(graph,"label","Highest-scoring label\nNeutral, happy, sad or angry",934,414,260,82,TEAL)
    right=("1;0.5","0;0.5")
    left=("0;0.5","1;0.5")
    down=("0.5;1","0.5;0")
    edges=[("window","eligible","",right),("eligible","score","Yes",right),
           ("score","combine","",right),("combine","threshold","",down),
           ("eligible","insufficient","No",down),("threshold","unknown","No",left),
           ("threshold","label","Yes",down)]
    for i,(a,b,value,sides) in enumerate(edges):
        line(graph,f"path{i}",a,b,value,sides)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for key, build in (("voxnadi_system_architecture",architecture),("voxnadi_emotion_decisions",decisions)):
        file=Element("mxfile", host="app.diagrams.net", type="device")
        build(file)
        (OUT/f"{key}.drawio").write_bytes(tostring(file,encoding="utf-8",xml_declaration=True))


if __name__=="__main__":
    main()
