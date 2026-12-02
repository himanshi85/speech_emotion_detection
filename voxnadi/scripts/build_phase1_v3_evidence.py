"""Reconcile measured results and prepare the December Phase-I figures.

Reads sealed experiment files. Does not fit models or modify their selection.
Run with .venv311/bin/python (Matplotlib and scikit-learn are required).
"""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import math
import shutil
import statistics as st
from zipfile import ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/thesis/report-build-20261201-v3'
OLD = ROOT / 'artifacts/thesis/report-build-20261123-v2'
STUDY = ROOT / 'artifacts/experiments/generalisation-improvement-v3'
LANG = {'en':'English', 'hi':'Hindi', 'gu':'Gujarati'}
LABELS = ['neutral','happy','sad','angry']
COLORS = ['#2774ae','#d68126','#6f5aa6','#328c80']

def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def write(name,d):
    (OUT/name).parent.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_text(json.dumps(d,indent=2)+'\n')
def save(fig,name):
    for ext in ['png','svg']:
        fig.savefig(OUT/'figures'/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

def main():
    for d in ['figures','tables','reference','diagrams']: (OUT/d).mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    inventory=read(OUT/'source_inventory.json')
    for src in inventory:
        p=Path(src['path']);assert sha(p)==src['sha256']
        shutil.copy2(p,OUT/'reference'/p.name)
    template=Path(inventory[1]['path'])
    with ZipFile(template) as z:
        write('reference/package_inventory.json',{n:{'bytes':len(z.read(n)),'sha256':hashlib.sha256(z.read(n)).hexdigest(),'role':'editable' if n in ['word/document.xml','word/settings.xml','word/_rels/document.xml.rels','[Content_Types].xml','docProps/core.xml','docProps/app.xml'] else 'preserve'} for n in z.namelist()})
    for p in (OLD/'figures').iterdir():
        if p.is_file():shutil.copy2(p,OUT/'figures'/p.name)
    for p in (OLD/'diagrams').glob('*.drawio'):shutil.copy2(p,OUT/'diagrams'/p.name)
    (OUT/'artifact.md').write_text(f'''# Report execution contract
Reference: {template}, SHA-256 {sha(template)}. Six rendered reference pages, one A4 section. The supplied file is an academic outline with declaration and certificate components, rather than a finished thesis. Its seven-chapter order and preliminary order control this continuation of the existing report.

## Page system and typography
A4 portrait, one-inch margins on every side, header/footer distance 0.5 inch. Times New Roman 12 pt justified body, 1.5 line spacing. Main chapter headings: 16 pt bold uppercase centred. Section headings: 14 pt bold left. Subsections: 12 pt bold. Preliminary pages use Roman numbering, main chapters restart Arabic numbering, cover has no number. Paragraphs and captions follow the existing reviewed thesis. Figure captions below; table captions above. Captions numbered by chapter. Tables use fixed width, repeating headers, unsplit rows and legible 12 pt text. Longer original results may use dedicated appendix pages.

## Components and slots
word/document.xml: replace instructional outline with continuation of the existing seven-chapter manuscript. Clone the actual declaration and certificate paragraph/run patterns, preserving institutional wording while filling the supplied title, student and names. Leave original signatures, signing dates, unprovided academic ranks and HoD name for completion. Cover: exact presentation project title, VoxNadi system name, Himanshi Patel / 25MDS006, M.Tech Data Science Batch 2025, Dr. Archana Nigam and Dr. Sonam Nahar as academic supervisors, Hit Kalariya as industrial supervisor, PDEU department/institution and Semester III 2026–27. Acknowledgement names the supplied supervisors and institution. Abstract 250–300 words. TOC/list fields and bookmarks derive from the manuscript and receive verified cached pages after rendering. Main chapters: Introduction, Literature Review, Methodology, Implementation, Results and Analysis, Conclusion, Phase-II plan. References use consistent IEEE numbering. Appendices retain extended comparisons and histories.

## Package preservation and permitted changes
The reference part inventory is in reference/package_inventory.json. Preserve styles, theme, fonts, numbering, custom XML and unused opaque parts byte-for-byte. Body, settings, core metadata, document relationships, content types, new image parts and new pagination footers are editable. Changing section count from one outline to a front/body system is explicitly required by the requested format. Source files remain unchanged. No controls or embedded charts exist in the Word reference. Lists and table roles derive from the existing report, standard guidelines and required academic component patterns.

## Fidelity gates
Compare the declaration/certificate against rendered reference pages 5–6. Check A4 geometry, font/spacing, signatures left blank, numbered captions, all seven chapters, 250–300 word abstract, updated navigation, every table and figure, and every final rendered page. Keep checkpoint identifiers, paths, staffing, budget and implementation administration outside thesis prose. Preserve original measurements and distinguish reserved tests from exploratory validation.
''')
    frozen=read(STUDY/'selection/frozen_training.json')['runs'];assert len(frozen)==43
    selected=read(STUDY/'selection/screened_recipes.json')
    original=read(ROOT/'artifacts/experiments/full-ser-32k-v1/selection.json')
    reports={}; chosen={}; checks=[]; summary=[]
    for lang in LANG:
        recipe=selected[lang]['identity']
        active=[r for r in frozen if all(r['identity'][k]==recipe[k] for k in ['language','kind','condition','pooling','learning_rate','initialisation'])]
        assert sorted(r['identity']['seed'] for r in active)==[42,43,44]
        preserved=[r for r in original['runs'] if r['language']==lang and r['kind']==original['selected'][lang]['kind']]
        assert len(preserved)==3
        reports[lang]={}
        for name,rr in [('preserved',preserved),('new',active)]:
            rr=sorted(rr,key=lambda r:r['identity']['seed']);per=[]
            for r in rr:
                p=ROOT/r['run']/'validation_predictions.csv';pr=rows(p)
                y=[q['reference'] for q in pr];yp=[q['prediction'] for q in pr]
                rep=classification_report(y,yp,labels=LABELS,output_dict=True,zero_division=0)
                cm=confusion_matrix(y,yp,labels=LABELS).tolist()
                met={'accuracy':sum(a==b for a,b in zip(y,yp))/len(y),'macro_f1':st.mean(rep[c]['f1-score'] for c in LABELS),'uar':st.mean(rep[c]['recall'] for c in LABELS)}
                per.append(rep)
                checks.append({'language':lang,'condition':name,'seed':r['identity']['seed'],'prediction_file':str(p.relative_to(ROOT)),'sha256':sha(p),'clips':len(pr),'metrics':met})
                if name=='new':
                    for key,value in met.items():assert math.isclose(value,r['metrics'][key],abs_tol=1e-12)
                if r['identity']['seed']==42 and name=='new':chosen[lang]={'run':r,'predictions':pr,'confusion':cm}
            reports[lang][name]={c:{k: {'mean':st.mean(x[c][k] for x in per),'sd':st.stdev(x[c][k] for x in per)} for k in ['precision','recall','f1-score']}|{'support':per[0][c]['support']} for c in LABELS}
            source=next(x for x in rows(STUDY/'ensemble_summary.csv') if x['language']==lang and x['condition']==('new trained candidate' if name=='new' else 'preserved selected family'))
            vals=[x['metrics'] for x in checks if x['language']==lang and x['condition']==name]
            for key in ['accuracy','macro_f1','uar']:
                assert math.isclose(st.mean(v[key] for v in vals),float(source[key+'_mean']),abs_tol=1e-12)
                assert math.isclose(st.stdev(v[key] for v in vals),float(source[key+'_sd']),abs_tol=1e-12)
            summary.append(source)
    write('verified_validation.json',{'checks':checks,'class_results':reports,'summary':summary,'new_runs':{k:v['run']['run'] for k,v in chosen.items()}})
    # All raw histories remain visible. Common unweighted CE supports the
    # before/after interpretation despite different optimisation samplers.
    for lang in LANG:
        r=chosen[lang]['run'];hist=r['history'];epochs=[x['epoch'] for x in hist]
        fig,grid=plt.subplots(2,2,figsize=(6.3,4.7),layout='constrained')
        axes=grid.ravel()
        for ax,key,title in zip(axes,['unweighted_loss','accuracy','macro_f1'],['Cross-entropy (unweighted)','Accuracy','Macro F1']):
            for part,color in [('train',COLORS[0]),('validation',COLORS[1])]:
                ax.plot(epochs,[x[part][key] for x in hist],label=part.title(),color=color,lw=1.8)
            ax.axvline(r['best_epoch'],color='#555555',ls=':',lw=1.2,label='Selected epoch')
            ax.set(xlabel='Epoch',title=title);ax.grid(alpha=.18)
            if key!='unweighted_loss':ax.set_ylim(0,1.03)
        axes[3].axis('off')
        axes[3].legend(*axes[0].get_legend_handles_labels(),loc='center',frameon=False,fontsize=10)
        save(fig,f'{lang}_improved_learning')
        cm=np.array(chosen[lang]['confusion']);prop=cm/cm.sum(1,keepdims=True)
        fig,ax=plt.subplots(figsize=(5.4,4.5),layout='constrained');ax.imshow(prop,vmin=0,vmax=1,cmap='Blues')
        for i in range(4):
            for j in range(4):ax.text(j,i,f'{cm[i,j]}\n{100*prop[i,j]:.1f}%',ha='center',va='center',fontsize=11,color='white' if prop[i,j]>.57 else '#172b4d')
        ax.set(xticks=range(4),yticks=range(4),xticklabels=[c.title() for c in LABELS],yticklabels=[c.title() for c in LABELS],xlabel='Predicted emotion',ylabel='Reference emotion',title=f'{LANG[lang]} validation, seed 42 (n={cm.sum():,})')
        save(fig,f'{lang}_improved_confusion')
    fig,ax=plt.subplots(figsize=(9,4.2),layout='constrained');x=np.arange(3);w=.24
    conditions=['preserved selected family','new trained candidate','fixed 50:50 ensemble']
    allsummary=rows(STUDY/'ensemble_summary.csv')
    for i,c in enumerate(conditions):
        rr=[next(r for r in allsummary if r['language']==l and r['condition']==c) for l in LANG]
        vals=[100*float(r['macro_f1_mean']) for r in rr]
        bars=ax.bar(x+(i-1)*w,vals,w,yerr=[100*float(r['macro_f1_sd']) for r in rr],capsize=3,color=COLORS[i],label=['Preserved selected family','New XLS-R candidate','Fixed 50:50 ensemble'][i])
        ax.bar_label(bars,labels=[f'{v:.1f}' for v in vals],padding=5,fontsize=9)
    ax.set(xticks=x,xticklabels=list(LANG.values()),ylim=(0,108),ylabel='Validation Macro F1 (%)');ax.legend(loc='upper center',bbox_to_anchor=(.5,1.18),ncol=3,fontsize=9);ax.grid(axis='y',alpha=.18)
    save(fig,'validation_improvement')
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    for ax,(lang,name) in zip(axes,LANG.items()):
        x=np.arange(4)
        for i,cond in enumerate(['preserved','new']):
            values=[100*reports[lang][cond][c]['f1-score']['mean'] for c in LABELS]
            errors=[100*reports[lang][cond][c]['f1-score']['sd'] for c in LABELS]
            ax.bar(x+(i-.5)*.36,values,.36,yerr=errors,capsize=2,color=COLORS[i],label='Preserved' if i==0 else 'New XLS-R')
        ax.set(title=name,xticks=x,xticklabels=['Neutral','Happy','Sad','Angry'],ylim=(0,109));ax.tick_params(axis='x',rotation=25);ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Validation emotion F1 (%)');axes[1].legend(loc='upper center',bbox_to_anchor=(.5,1.25),ncol=2)
    save(fig,'validation_emotion_f1')
    fig,axes=plt.subplots(1,3,figsize=(11.5,3.5),layout='constrained')
    rocdata={}
    for ax,(lang,name) in zip(axes,LANG.items()):
        pp=chosen[lang]['predictions'];rocdata[lang]={}
        for c,color in zip(LABELS,COLORS):
            y=[int(r['reference']==c) for r in pp];probs=[float(r['p_'+c]) for r in pp];fpr,tpr,_=roc_curve(y,probs);area=auc(fpr,tpr);rocdata[lang][c]=float(area)
            ax.plot(fpr,tpr,color=color,label=f'{c.title()} ({area:.3f})')
        ax.plot([0,1],[0,1],ls=':',color='gray');ax.set(title=name,xlabel='False positive rate',xlim=(0,1),ylim=(0,1));ax.legend(fontsize=7,loc='lower right')
    axes[0].set_ylabel('True positive rate');save(fig,'improved_validation_roc');write('validation_roc.json',rocdata)
    # Dataset totals and class/role distributions used for native slide charts.
    data=read(ROOT/'artifacts/experiments/full-ser-32k-v1/manifest.json')['records']
    dataset_counts={l:dict(Counter(r['label'] for r in data if r['language']==l)) for l in LANG}
    write('presentation_data.json',{'languages':LANG,'labels':LABELS,'class_results':reports,'validation_summary':allsummary,'dataset_counts':dataset_counts,'new_confusions':{k:v['confusion'] for k,v in chosen.items()},'new_runs':{k:{'best_epoch':v['run']['best_epoch'],'epochs':len(v['run']['history'])} for k,v in chosen.items()},'old_summary':read(ROOT/'artifacts/experiments/full-ser-32k-v1/summary/summary.json')['model_comparison']})
    # The report uses genuine exported histories, predictions and source roles.
    write('evidence_verification.json',{'passed':True,'new_fits':len(frozen),'by_language':dict(Counter(r['identity']['language'] for r in frozen)),'validation_prediction_files_recomputed':len(checks),'source_inventory_unchanged':True,'dataset_total':len(data),'training_or_selection_modified':False,'new_figures':[p.name for p in (OUT/'figures').glob('*improv*')],'protected_inputs':{str(p.relative_to(ROOT)):sha(p) for p in [STUDY/'selection/frozen_training.json',STUDY/'selection/screened_recipes.json',STUDY/'ensemble_summary.csv',ROOT/'artifacts/experiments/full-ser-32k-v1/selection.json']}})
    print(json.dumps({'new_fits':len(frozen),'validation_files_checked':len(checks),'dataset_counts':dataset_counts}))

if __name__=='__main__':main()
