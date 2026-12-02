import {acousticFrameAt, bindPlaybackSpectrum, connectSpectrum} from './signals.js';

const $=(s)=>document.querySelector(s);
const app=$('#app');
const esc=(value)=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fixed=(x,n=3)=>x==null?'—':Number(x).toFixed(n);
const pct=x=>x==null?'—':`${(x*100).toFixed(1)}%`;
const clock=s=>`${Math.floor(s/60)}:${Math.floor(s%60).toString().padStart(2,'0')}`;
const names={en:'English',hi:'Hindi',gu:'Gujarati'};
const colours={neutral:'#9aaca4',happy:'#cfad62',sad:'#7a9fb1',angry:'#c57d70',unknown:'#b5a3c5',insufficient_evidence:'#d5ddda'};
const nice=s=>s.replaceAll('_',' ');
let overview,savedSessions=[],selectedSession=null,selectedRun=null,pollTimer,routeVersion=0,recording=null,inputMode='upload',captureSetup=null;
let predictionRequest=0,predictionRows=[],predictionPage=0;
let selectedExperiment=null;
let inputPreviewUrl=null;
let releaseResult = null;
function clearInputPreview(){const player=$('#input-preview');if(player){player.pause();player.removeAttribute('src');}if(inputPreviewUrl)URL.revokeObjectURL(inputPreviewUrl);inputPreviewUrl=null;}
function clearResult() {
  releaseResult?.();
  releaseResult = null;
}
async function api(url,options={}){const response=await fetch(url,{...options,headers:options.body instanceof Blob?options.headers:{'Content-Type':'application/json',...options.headers}});if(!response.ok){let error;try{error=await response.json();}catch{error={detail:`Request failed (${response.status})`};}throw new Error(typeof error.detail==='string'?error.detail:JSON.stringify(error.detail));}return response.json();}
function toast(message,error=false){const t=$('#toast');t.textContent=message;t.className=error?'error':'';t.style.display='block';clearTimeout(t._timeout);t._timeout=setTimeout(()=>t.style.display='none',7000);}
function pill(status){return `<span class="pill ${esc(status)}">${esc(nice(status))}</span>`;}
function stat(label,value,detail='',text=false){return `<div class="stat"><div class="label">${esc(label)}</div><div class="value ${text?'text':''}">${esc(value)}</div><div class="detail">${esc(detail)}</div></div>`;}
function heading(eyebrow,title,description,action=''){return `<div class="page-heading"><div><div class="eyebrow">${eyebrow}</div><h1>${title}</h1><p>${description}</p></div>${action}</div>`;}
function artifact(path,label,cls='link'){return `<a class="${cls}" href="/api/artifacts/${path.split('/').map(encodeURIComponent).join('/')}" target="_blank" rel="noopener">${esc(label)}</a>`;}
function frozenNote(){return `<div class="notice info">Architecture selection and application thresholds were frozen before opening the test partitions. WavLM is pretrained and frozen; its emotion classification head was trained in this project.</div>`;}

function aggregateTable(evaluation=overview.evaluation,testLabel='CREMA-D · unseen actors'){return `<div class="table-wrap"><table><thead><tr><th>MODEL / CORPUS</th><th>MACRO F1</th><th>UAR</th><th>ACCURACY</th></tr></thead><tbody>${(evaluation?.aggregate||[]).map(r=>`<tr><td><strong>${r.kind==='wavlm'?'WavLM head':'MFCC baseline'}</strong><br><small>${r.split==='test'?testLabel:'RAVDESS · external corpus'}</small></td>${['macro_f1','uar','accuracy'].map(k=>`<td>${fixed(r[k+'_mean'])}<br><small class="muted">± ${fixed(r[k+'_std'])}</small></td>`).join('')}</tr>`).join('')}</tbody></table></div>`;}

const benchmarkPath = 'experiments/weighting-matrix-v1/';
const benchmarkCorpora = {
  en: [['test', 'CREMA-D'], ['external_test', 'RAVDESS']],
  hi: [['test', 'Hindi acted-speech study']],
  gu: [['test', 'Basis Gujarati subset']],
};
const benchmarkLanguages = {en: 'english', hi: 'hindi', gu: 'gujarati'};
const benchmarkModels = {mfcc_inverse: 'MFCC baseline', wavlm_inverse: 'WavLM head'};
const emotionLabels = ['neutral', 'happy', 'sad', 'angry'];
const timelineCheckPath = 'verification/public_conversation_checks/sbc006-blind-v1/';

function timelineCheckPanel(check) {
  return `<section class="panel timeline-check">
    <div class="panel-heading"><h2>How the timeline is checked</h2><span class="badge">Reference comparison</span></div>
    <p>Playback, transcript and tracks use one audio clock. To check prediction accuracy, compare the speaker and overlap intervals against a separately annotated recording.</p>
    ${check ? `<p class="caption"><strong>SBC006 · ${fixed(check.analysis_duration_seconds / 60, 0)} minutes of English conversation</strong></p>
    <div class="cue-grid">
      <div><small>Speaker labels</small><strong>${check.detected_speaker_count} detected · ${check.reference_speaker_count} reference</strong></div>
      <div><small>Diarization error</small><strong>${pct(check.diarization.der)}</strong></div>
      <div><small>Overlap recall</small><strong>${pct(check.overlap_frames.recall)}</strong></div>
    </div>
    <p class="caption">Overlap recall is the share of annotated simultaneous speech the app found. This recording has speaker timing annotations. Vocal expression accuracy needs its own labels.</p>
    <div class="inline-links">${artifact(timelineCheckPath + 'speaker_timeline.png', 'Compare reference and detected tracks')}${artifact(timelineCheckPath + 'summary.json', 'Scoring details')}</div>`
      : '<p class="caption">The external timing comparison is unavailable in this copy of VoxNadi.</p>'}
  </section>`;
}

function meanAndSpread(values) {
  const mean = values.reduce((total, value) => total + value, 0) / values.length;
  const variance = values.length > 1
    ? values.reduce((total, value) => total + (value - mean) ** 2, 0) / (values.length - 1)
    : 0;
  return `${fixed(mean)} ± ${fixed(Math.sqrt(variance))}`;
}

async function renderEvaluation(version) {
  const [{results}, timelineCheck] = await Promise.all([
    api('/api/artifacts/' + benchmarkPath + 'evaluation.json'),
    api('/api/artifacts/' + timelineCheckPath + 'summary.json').catch(() => null),
  ]);
  if (version !== routeVersion) return;
  app.innerHTML = heading('BENCHMARKS', 'Model evaluation',
    'Compare measured clip results in English, Hindi and Gujarati.') + `
    <section class="panel">
      <div class="toolbar evaluation-controls">
        <label>Language <select id="eval-language">${Object.entries(names).map(([key,name])=>`<option value="${key}">${name}</option>`).join('')}</select></label>
        <label>Benchmark <select id="eval-corpus"></select></label>
        <label>Run detail <select id="eval-model" aria-label="Model for run detail">${Object.entries(benchmarkModels).reverse().map(([key,name])=>`<option value="${key}">${name}</option>`).join('')}</select></label>
      </div>
      <p class="caption">These benchmarks score individual clips. Conversation-level evaluation is tracked separately in the pilot.</p>
      <div class="inline-links">
        ${artifact(benchmarkPath + 'evaluation_matrix.csv', 'Full evaluation CSV')}
        ${artifact(benchmarkPath + 'per_class.csv', 'Per-class CSV')}
        ${artifact(benchmarkPath + 'confusion_matrix.csv', 'Confusion matrices CSV')}
        <a class="link" href="#experiments">Training experiments</a>
      </div>
    </section>${timelineCheckPanel(timelineCheck)}<div id="benchmark-result"></div>`;
  const language = $('#eval-language');
  const corpus = $('#eval-corpus');
  const model = $('#eval-model');
  const render = () => {
    const rows = results.filter(row => row.language === benchmarkLanguages[language.value] &&
      row.split === corpus.value && Object.hasOwn(benchmarkModels, row.condition));
    const run = rows.find(row => row.condition === model.value && row.seed === 42);
    if (!run) {
      $('#benchmark-result').innerHTML = '<section class="panel">Saved metrics are unavailable for this benchmark.</section>';
      return;
    }
    const models = Object.entries(benchmarkModels).map(([key, name]) => {
      const runs = rows.filter(row => row.condition === key);
      return `<tr><th scope="row">${name}</th>${['macro_f1', 'uar', 'accuracy'].map(metric =>
        `<td>${runs.length ? meanAndSpread(runs.map(row => row[metric])) : '—'}</td>`).join('')}</tr>`;
    }).join('');
    const perClass = emotionLabels.map(label => {
      const values = run.classification_report[label];
      return `<tr><th scope="row">${label}</th><td>${fixed(values.precision)}</td><td>${fixed(values.recall)}</td><td>${fixed(values['f1-score'])}</td><td>${values.support}</td></tr>`;
    }).join('');
    const support = run.confusion_matrix.flat().reduce((total, value) => total + value, 0);
    const curves = benchmarkPath + run.run_dir + '/learning_curves';
    $('#benchmark-result').innerHTML = `
      <section class="panel">
        <div class="panel-heading"><h2>${esc(corpus.selectedOptions[0].textContent)}</h2><span class="badge">${support} test clips</span></div>
        <div class="table-wrap"><table><thead><tr><th scope="col">Model</th><th scope="col">Macro F1</th><th scope="col">Unweighted recall</th><th scope="col">Accuracy</th></tr></thead><tbody>${models}</tbody></table></div>
        <p class="caption">Mean ± sample standard deviation across training seeds. Both models use their original inverse-frequency class weights.</p>
      </section>
      <div class="grid-two equal evaluation-grid">
        <section class="panel">
          <div class="panel-heading"><h2>Learning curves</h2><span class="badge">${benchmarkModels[run.condition]} · seed 42</span></div>
          <img class="figure" src="/api/artifacts/${curves.split('/').map(encodeURIComponent).join('/')}.svg" alt="Measured training and validation loss, accuracy and macro F1 by epoch">
          <div class="inline-links">${artifact(curves + '.svg', 'Download SVG')}${artifact(curves + '.png', 'Download PNG')}</div>
          <h2 class="spaced">Per-class results</h2>
          <div class="table-wrap"><table class="spaced-small"><thead><tr><th scope="col">Class</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1</th><th scope="col">Clips</th></tr></thead><tbody>${perClass}</tbody></table></div>
        </section>
        <section class="panel">
          <div class="panel-heading"><h2>Confusion matrix</h2></div>
          <label><input type="checkbox" id="normalise-confusion"> Show percentages by reference class</label>
          <div class="table-wrap"><table class="benchmark-matrix spaced-small" aria-label="Reference labels by row and predicted labels by column">
            <thead><tr><th scope="col">Reference</th>${emotionLabels.map(label=>`<th scope="col">${label}</th>`).join('')}</tr></thead>
            <tbody id="benchmark-confusion"></tbody>
          </table></div>
          <p class="caption">${benchmarkModels[run.condition]} · seed 42 · test predictions. Rows show the reference and columns show the prediction.</p>
        </section>
      </div>`;
    const normalise = $('#normalise-confusion');
    const renderMatrix = () => {
      $('#benchmark-confusion').innerHTML = run.confusion_matrix.map((row, i) => {
        const total = row.reduce((sum, count) => sum + count, 0);
        return `<tr><th scope="row">${emotionLabels[i]}</th>${row.map((count, j) =>
          `<td${i === j ? ' class="correct"' : ''}>${normalise.checked ? (total ? pct(count / total) : '—') : count}</td>`).join('')}</tr>`;
      }).join('');
    };
    normalise.onchange = renderMatrix;
    renderMatrix();
  };
  language.onchange = () => {
    corpus.innerHTML = benchmarkCorpora[language.value].map(([key, name]) => `<option value="${key}">${name}</option>`).join('');
    render();
  };
  corpus.onchange = model.onchange = render;
  language.onchange();
}

function renderOverview(){
 const checkpoints=overview.checkpoints.checkpoints;const completed=checkpoints.filter(c=>c.status==='completed').length;
 app.innerHTML=heading('PROJECT AT A GLANCE','From speech to measured evidence','Training, conversation analysis and thesis evidence in one workspace.',`<a class="button" href="#evidence">Open evidence ↗</a>`)+
 `<section class="hero"><div><div class="eyebrow">RESEARCH MILESTONE</div><h2>Two representations. Six real experiments.</h2><p>Both emotion classifiers have completed training. Compare learning curves, inspect predictions and explore how performance changes across corpora.</p><a href="#experiments" class="button primary">Explore experiments <span>→</span></a></div><div class="hero-stat">${overview.runs.filter(r=>r.status==='completed'&&r.purpose==='research').length}<small>COMPLETED TRAINING RUNS</small></div></section>`+
 `<div class="stats">${stat('Audited four-class audio',overview.audit?.selected_valid_clips?.toLocaleString()||'Pending','CREMA-D + RAVDESS · exclusions logged')}${stat('Selected representation',overview.selection?.selected_kind==='wavlm'?'WavLM':'Pending','Validation-only selection · seed 42',true)}${stat('Training seeds','42 / 43 / 44','Fixed actor split · 64 / 13 / 14',true)}${stat('Main checkpoints',`${completed} / 8`,'Expand each checkpoint to inspect evidence')}</div>`+
 `<div class="grid-two"><section class="panel"><div class="panel-heading"><h2>Held-out English results</h2><small>MEAN ± SD · THREE SEEDS</small></div>${aggregateTable()}<p class="caption">Four-class utterance predictions. External results are retained regardless of score. Corpus transfer remains a limitation.</p></section><section class="panel"><div class="panel-heading"><h2>Validation comparison</h2><span class="badge">Model selection</span></div>${(overview.selection?.architectures||[]).map(r=>`<div class="bar-row"><span>${r.kind==='wavlm'?'WavLM head':'MFCC baseline'}</span><div class="bar-track"><div class="bar-fill" style="width:${100*r.mean_validation_macro_f1}%"></div></div><strong>${fixed(r.mean_validation_macro_f1)}</strong></div>`).join('')}<p class="caption">Mean best-validation macro F1. The selected architecture uses its seed-42 best checkpoint for conversation analysis.</p><div class="notice">Next evidence needed: continuous English, Hindi and Gujarati conversations, with independent annotations from two fluent raters.</div><a class="link" href="#pilot">Open conversation pilot →</a></section></div>`+
 `<div class="section-row"><div><h2>Project checkpoints</h2><p>Main checkpoints track implementation. Model checkpoints preserve training progress.</p></div><span class="badge">CP0—CP7</span></div><div class="cp-grid">${checkpoints.map(c=>{const done=c.sub_checkpoints.filter(s=>s.status==='completed').length;return `<details class="checkpoint"><summary><div class="cp-id">${c.id}${pill(c.status)}</div><h3>${esc(c.title)}</h3><div class="progress"><i style="width:${100*done/c.sub_checkpoints.length}%"></i></div><small>${done} of ${c.sub_checkpoints.length} sub-checkpoints complete · expand ↓</small></summary><ul>${c.sub_checkpoints.map(s=>`<li><strong>${s.id} ${esc(s.title)}</strong><br>${pill(s.status)}<p>${esc(s.finding||'Awaiting implementation or verification.')}</p>${s.evidence.map(e=>e.startsWith('artifacts/')?artifact(e.slice(10),e.split('/').pop()):`<code>${esc(e)}</code>`).join('<br>')}</li>`).join('')}</ul></details>`;}).join('')}</div>`;
}

async function renderExperiments(){
 const version=routeVersion;
 const experiment=selectedExperiment;
 const scope=experiment?await api('/api/experiments/'+experiment):overview;
 if(version!==routeVersion||selectedExperiment!==experiment)return;
 const research=scope.runs.filter(r=>r.purpose==='research'&&r.status==='completed');
 if(!research.some(r=>r.run_id===selectedRun))selectedRun=scope.selection?.deployment_run_id||research[0]?.run_id;
 const prefix=experiment?'experiments/'+experiment+'/artifacts/':'';
 const query=experiment?'?experiment='+experiment:'';
 const studies=overview.experiments||[];
 const switcher=studies.length?`<div class="toolbar spaced" aria-label="Training experiment"><button data-study="" aria-pressed="${!experiment}">English benchmark</button>${studies.map(study=>`<button data-study="${esc(study.id)}" aria-pressed="${study.id===experiment}">${esc(study.language)} experiment</button>`).join('')}</div>`:'';
 const summary=experiment?`<section class="panel"><h2>Held-out ${esc(scope.language)} recordings</h2><p class="caption">Acted speech from ${esc(scope.test_speakers)} unseen speakers. Scores show mean and standard deviation across three training seeds. Conversation analysis uses the frozen English model.</p>${aggregateTable(scope.evaluation,scope.language+' · unseen speakers')}<div class="inline-links">${artifact('thesis/Hindi_Gujarati_Emotion_Extension.md','Hindi and Gujarati study notes')}</div></section>`:'';
 const note=experiment?`<div class="notice info">The training runs use the same four labels and model settings as the English benchmark. Selection used validation macro F1.</div>`:frozenNote();
 const partitions=experiment?`<option value="test">${esc(scope.language)} held-out test</option>`:'<option value="test">CREMA-D test</option><option value="external_test">RAVDESS external</option>';
 const predictionView=(!experiment||scope.predictions_available)?`<div class="section-row"><h2>Inspect recording predictions</h2></div><div class="toolbar"><select id="prediction-split" aria-label="Prediction partition"><option value="validation">Validation</option>${partitions}</select><label><input type="checkbox" id="errors-only"> Misclassified recordings only</label><span id="prediction-count" class="muted"></span></div><div id="predictions"></div>`:'<p class="caption">Per-record inspection is available in the local research copy with the authorised dataset.</p>';
 app.innerHTML=heading('REPRODUCIBLE TRAINING','Experiments','Every curve and prediction below comes from a saved training run.')+switcher+summary+`<div class="run-grid">${research.map(r=>`<button class="run-card ${r.run_id===selectedRun?'selected':''}" data-run="${r.run_id}"><span class="score">${fixed(r.best_validation_macro_f1)}</span><strong>${r.kind==='wavlm'?'WavLM classifier':'MFCC baseline'}</strong><small>Seed ${r.seed} · best epoch ${r.best_epoch}<br>${r.run_id===scope.selection?.deployment_run_id?(experiment?'Selected for '+esc(scope.language)+' study':'Selected for application'):'Completed research run'}</small></button>`).join('')}</div><div id="run-detail" class="panel"><div class="loading">Loading run evidence…</div></div>`;
 document.querySelectorAll('[data-study]').forEach(button=>button.onclick=()=>{
  selectedExperiment=button.dataset.study||null;
  selectedRun=null;
  renderExperiments().catch(e=>toast(e.message,true));
 });
 if(!selectedRun)return;
 document.querySelectorAll('[data-run]').forEach(b=>b.onclick=()=>{selectedRun=b.dataset.run;renderExperiments().catch(e=>toast(e.message,true));});
 const requestedRun=selectedRun;const run=await api(`/api/runs/${requestedRun}${query}`);if(version!==routeVersion||selectedExperiment!==experiment||selectedRun!==requestedRun)return;
 $('#run-detail').innerHTML=`<div class="panel-heading"><div><h2>${run.kind==='wavlm'?'Frozen WavLM + trained emotion head':'40 MFCC means and standard deviations + trained head'}</h2><p class="caption">${esc(run.run_id)}</p></div>${pill(run.status)}</div><div class="stats">${stat('Best validation macro F1',fixed(run.best_validation_macro_f1),'Earliest highest-scoring epoch')}${stat('Best epoch',run.best_epoch,`${run.history.length} epochs completed · patience 8`)}${stat('Training time',`${fixed(run.elapsed_seconds,1)} s`,'Head training · excludes feature extraction')}${stat('Input features',run.input_size,run.encoder_frozen?'Pretrained encoder frozen':'80 acoustic summary features')}</div><img class="figure" src="/api/artifacts/${prefix}runs/${run.run_id}/learning_curves.svg" alt="Measured training and validation loss, accuracy and macro F1 across epochs"><div class="inline-links">${artifact(`${prefix}runs/${run.run_id}/learning_curves.svg`,'Curves SVG')}${artifact(`${prefix}runs/${run.run_id}/learning_curves.png`,'300 dpi PNG')}${artifact(`${prefix}runs/${run.run_id}/history.csv`,'History CSV')}</div>${note}<div class="grid-two equal"><div><h3>Validation confusion matrix</h3><img class="figure" src="/api/artifacts/${prefix}runs/${run.run_id}/validation_confusion_normalised.svg" alt="Normalised validation confusion matrix"><div class="inline-links">${artifact(`${prefix}runs/${run.run_id}/validation_confusion.svg`,'Raw counts')}${artifact(`${prefix}runs/${run.run_id}/validation_metrics.json`,'Per-class metrics')}</div></div><div><h3>Per-class validation results</h3><table class="spaced"><thead><tr><th>CLASS</th><th>PRECISION</th><th>RECALL</th><th>F1 / N</th></tr></thead><tbody>${['neutral','happy','sad','angry'].map(k=>{const m=run.best_validation_metrics.classification_report[k];return `<tr><td><i class="class-dot" style="background:${colours[k]}"></i>${k}</td><td>${fixed(m.precision)}</td><td>${fixed(m.recall)}</td><td>${fixed(m['f1-score'])} / ${m.support}</td></tr>`;}).join('')}</tbody></table><p class="caption">${esc(run.selection_reason)}</p><details class="code spaced"><summary>Training configuration and feature definition</summary><pre>${esc(JSON.stringify({spec:run.spec,features:run.feature_definition,split_id:run.split_id},null,2))}</pre></details></div></div>${predictionView}`;
 if($('#prediction-split')){
  $('#prediction-split').onchange=loadPredictions;
  $('#errors-only').onchange=loadPredictions;
  await loadPredictions();
 }
}
async function loadPredictions(){
 const request=++predictionRequest,run=selectedRun,split=$('#prediction-split').value,errors=$('#errors-only').checked;
 const experiment=selectedExperiment;
 const scope=experiment?'&experiment='+experiment:'';
 const rows=await api(`/api/runs/${run}/predictions?split=${split}&errors_only=${errors}${scope}`);
 if(!$('#predictions')||selectedExperiment!==experiment||selectedRun!==run||request!==predictionRequest)return;
 predictionRows=rows;predictionPage=0;$('#prediction-count').textContent=`${rows.length} recordings`;
 $('#predictions').innerHTML='<div class="toolbar"><input id="prediction-search" type="text" placeholder="Search recording or actor" aria-label="Search recording or actor"></div><div id="prediction-table"></div>';
 $('#prediction-search').oninput=()=>{predictionPage=0;renderPredictionTable();};renderPredictionTable();
}
function renderPredictionTable(){
 const query=$('#prediction-search').value.trim().toLowerCase();
 const scope=selectedExperiment?'?experiment='+selectedExperiment:'';
 const rows=predictionRows.filter(r=>`${r.clip_id} ${r.speaker_id}`.toLowerCase().includes(query));
 const pageSize=20,pages=Math.max(1,Math.ceil(rows.length/pageSize));predictionPage=Math.min(predictionPage,pages-1);
 $('#prediction-table').innerHTML=`<div class="table-wrap"><table><thead><tr><th>RECORDING / ACTOR</th><th>REFERENCE</th><th>PREDICTION</th><th>SCORE</th><th>LISTEN</th></tr></thead><tbody>${rows.slice(predictionPage*pageSize,(predictionPage+1)*pageSize).map(r=>`<tr><td>${esc(r.clip_id)}<br><small class="muted">${esc(r.speaker_id)}</small></td><td>${esc(r.true_label)}</td><td>${r.true_label===r.predicted_label?'✓':'↗'} ${esc(r.predicted_label)}</td><td>${fixed(r.score)}</td><td><audio class="prediction-audio" controls preload="none" src="/api/clips/${encodeURIComponent(r.clip_id)}/audio${scope}"></audio></td></tr>`).join('')}</tbody></table></div><div class="toolbar spaced"><button id="previous-predictions" ${predictionPage===0?'disabled':''}>← Previous</button><span class="muted">Page ${predictionPage+1} / ${pages} · ${rows.length} matches</span><button id="next-predictions" ${predictionPage>=pages-1?'disabled':''}>Next →</button></div><p class="caption">Scores are uncalibrated model outputs. Playback uses the original recording linked by its manifest ID.</p>`;
 $('#previous-predictions').onclick=()=>{predictionPage--;renderPredictionTable();};$('#next-predictions').onclick=()=>{predictionPage++;renderPredictionTable();};
}

async function renderAnalyse(){
 const version=routeVersion;savedSessions=(await api('/api/sessions')).filter(s=>s.source!=='verification');if(version!==routeVersion)return;
 clearInputPreview();
 clearResult();
 app.innerHTML = heading(selectedSession ? 'SAVED CONVERSATION' : 'NEW CONVERSATION',
   selectedSession ? 'Conversation results' : 'Analyse a conversation',
   selectedSession ? 'Play the recording, follow the transcript and export your results.' :
     'Choose a language, then upload a recording or record with your microphone.') + `
   <div class="session-layout">
     <div id="session-content"></div>
     <section class="session-list" aria-label="Saved conversations">
       <h2>Saved conversations</h2>
       <button class="button full-width spaced-small" id="new-session">＋ New analysis</button>
       ${savedSessions.length ? savedSessions.map(s => `<button class="session-button ${s.id===selectedSession?'selected':''}" data-session="${s.id}">${esc(s.name)}<small>${names[s.language]} · ${s.duration_seconds?clock(s.duration_seconds):'No audio'} · ${esc(nice(s.status))}</small></button>`).join('') :
         '<p class="caption">Your analysed conversations will appear here.</p>'}
     </section>
   </div>`;
 $('#new-session').onclick=()=>{if(recording||captureSetup)return toast('Finish the active capture first.');selectedSession=null;renderAnalyse();};document.querySelectorAll('[data-session]').forEach(b=>b.onclick=()=>{if(recording||captureSetup)return toast('Finish the active capture first.');selectedSession=b.dataset.session;renderAnalyse();});
 if(selectedSession)await showSession(selectedSession);else showInput();
}
function showInput(){
 $('#session-content').innerHTML = `
   <section class="panel input-setup">
     <h2>Audio details</h2>
     <div class="input-fields">
       <label>Audio language
         <select id="language" aria-label="Recording language"><option value="en">English</option><option value="hi">Hindi · हिन्दी</option><option value="gu">Gujarati · ગુજરાતી</option></select>
       </label>
       <label>Conversation name (optional)
         <input type="text" id="session-name" placeholder="Morning discussion" aria-label="Conversation name" maxlength="160">
       </label>
     </div>
     <label class="preview-choice">Expression model
       <select id="model-profile" aria-label="Expression model"><option value="stable">Current model</option><option value="language-preview-v1" disabled>Language-specific preview · Hindi / Gujarati</option></select>
     </label>
     <p class="caption" id="model-profile-note">The current expression model was trained on English. Language selection guides transcription.</p>
   </section>
   <section class="panel">
     <div class="input-modes" role="tablist" aria-label="Audio input method">
       <button role="tab" id="upload-tab" data-input-mode="upload" aria-controls="upload-panel">Upload audio</button>
       <button role="tab" id="record-tab" data-input-mode="record" aria-controls="record-panel">Record audio</button>
     </div>
     <div id="upload-panel" role="tabpanel" aria-labelledby="upload-tab">
       <label class="upload-zone" id="drop-zone"><span aria-hidden="true">↥</span><strong>Choose a recording or drop it here</strong>
         <small>WAV, MP3 and other supported audio · up to 250 MB and 30 minutes</small>
         <input class="file-picker" type="file" id="audio-file" accept="audio/*" aria-label="Choose a recording">
       </label>
       <p class="caption" id="file-name">No recording selected</p>
       <audio id="input-preview" class="audio-player hidden" controls preload="metadata" aria-label="Selected audio preview"></audio>
       <div class="toolbar spaced"><button class="primary" id="upload-analyse" disabled>Analyse recording →</button></div>
     </div>
     <div id="record-panel" role="tabpanel" aria-labelledby="record-tab" hidden>
       <h3>Record a conversation</h3>
       <p class="caption">Allow microphone access in your browser. You can record up to 30 minutes and see provisional updates as you speak.</p>
       <div class="toolbar spaced"><button class="primary" id="start-live">Start microphone</button></div>
       <div id="live-state"></div>
     </div>
   </section>
   <p class="caption">Vocal expression is an estimate. Live microphone output is provisional; stopping saves the final reconciled result.</p>`;
 const updateProfile=()=>{const preview=$('#model-profile').value!=='stable';$('#model-profile-note').textContent=preview?'Uses the selected language’s trained XLS-R model. Preview: continuous-conversation accuracy is not yet verified. Microphone expression waits for final analysis.':'The current expression model was trained on English. Language selection guides transcription.';};
 $('#language').onchange=()=>{const enabled=['hi','gu'].includes($('#language').value);$('#model-profile option[value="language-preview-v1"]').disabled=!enabled;if(!enabled)$('#model-profile').value='stable';updateProfile();};
 $('#model-profile').onchange=updateProfile;
 document.querySelectorAll('[data-input-mode]').forEach(button=>{button.onclick=()=>{inputMode=button.dataset.inputMode;setInputMode();};button.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();const next=button.dataset.inputMode==='upload'?$('#record-tab'):$('#upload-tab');next.click();next.focus();}};});setInputMode();
 let file=null;const choose=f=>{file=f;$('#file-name').textContent=f?.name||'No recording selected';$('#upload-analyse').disabled=!file;clearInputPreview();const player=$('#input-preview');inputPreviewUrl=file?URL.createObjectURL(file):null;player.classList.toggle('hidden',!file);if(inputPreviewUrl)player.src=inputPreviewUrl;};$('#audio-file').onchange=e=>choose(e.target.files[0]);const drop=$('#drop-zone');drop.ondragover=e=>e.preventDefault();drop.ondrop=e=>{e.preventDefault();choose(e.dataTransfer.files[0]);};
 $('#upload-analyse').onclick=async()=>{try{if(!file)return;$('#upload-analyse').disabled=true;$('#upload-analyse').textContent='Preparing audio…';const session=await api('/api/sessions',{method:'POST',body:JSON.stringify({name:$('#session-name').value||file.name,language:$('#language').value,model_profile:$('#model-profile').value})});selectedSession=session.id;await api(`/api/sessions/${session.id}/audio`,{method:'PUT',body:file,headers:{'Content-Type':'application/octet-stream','X-Filename':encodeURIComponent(file.name)}});await api(`/api/sessions/${session.id}/analyse`,{method:'POST',body:'{}'});await renderAnalyse();}catch(e){toast(e.message,true);if($('#upload-analyse')){$('#upload-analyse').disabled=false;$('#upload-analyse').textContent='Analyse recording →';}}};
 $('#start-live').onclick=()=>startCapture().catch(e=>{toast(e.name === 'NotAllowedError' ? 'Microphone access was denied. Allow access in your browser or upload audio instead.' : e.message,true);cleanupCapture();});
}
function setInputMode(){
 document.querySelectorAll('[data-input-mode]').forEach(button=>{const active=button.dataset.inputMode===inputMode;button.classList.toggle('selected',active);button.setAttribute('aria-selected',String(active));button.tabIndex=active?0:-1;});
 $('#upload-panel').hidden=inputMode!=='upload';$('#record-panel').hidden=inputMode!=='record';
 if(inputMode==='record')$('#input-preview').pause();
}
function lockCaptureInputs(locked){
 for(const selector of ['#language','#session-name','#model-profile','[data-input-mode]'])document.querySelectorAll(selector).forEach(el=>el.disabled=locked);
}

const analysisStages = [
  ['vad', 'Find speech'],
  ['diarization', 'Separate speakers'],
  ['emotion', 'Estimate expression'],
  ['acoustics', 'Measure vocal cues'],
  ['transcription', 'Build transcript'],
];

function processingPanel(session) {
  const active = session.status === 'processing' ? analysisStages.findIndex(([key]) => key === session.stage) : -1;
  return `<div class="signal-panel processing-panel">
    <div class="signal-header"><span>ANALYSIS IN PROGRESS</span><span>${session.status === 'queued' ? 'Queued' : 'Processing'}</span></div>
    <h3>${active < 0 ? 'Waiting for the analysis worker' : analysisStages[active][1]}</h3>
    <div class="analysis-sweep" aria-hidden="true"></div>
    <ol class="analysis-stages">
      ${analysisStages.map(([, label], i) => `<li${i === active ? ' aria-current="step"' : i < active ? ' class="past-stage"' : ''}>${label}</li>`).join('')}
    </ol>
  </div>`;
}

function signalMonitor(prefix, status) {
  return `<section class="signal-panel" aria-label="Audio frequency spectrum">
    <div class="signal-header"><span>FREQUENCY SPECTRUM</span><span id="${prefix}-spectrum-status">${status}</span></div>
    <canvas id="${prefix}-spectrum" aria-label="Relative signal strength from 100 Hz to 8 kHz"></canvas>
    <div class="frequency-scale" aria-hidden="true">
      <span>100 Hz</span><span>500 Hz</span><span>1 kHz</span><span>4 kHz</span><span>8 kHz</span>
    </div>
  </section>`;
}

async function showSession(id){
 const version=routeVersion;const session=await api(`/api/sessions/${id}`);if(version!==routeVersion||id!==selectedSession)return;
 const listLabel=document.querySelector(`[data-session="${id}"] small`);if(listLabel)listLabel.textContent=`${names[session.language]} · ${session.duration_seconds?clock(session.duration_seconds):'No audio'} · ${nice(session.status)}`;
 const container=$('#session-content');
 if(['completed','completed_with_warnings'].includes(session.status)){
   const result=await api(`/api/sessions/${id}/result`);if(version!==routeVersion||id!==selectedSession)return;renderResult(session,result);return;
 }
 const processing = ['queued', 'processing'].includes(session.status);
 const state = `${id}:${session.status}:${session.stage || ''}`;
 if (processing && container.dataset.processingState === state) {
   pollTimer = setTimeout(() => showSession(id).catch(error => toast(error.message, true)), 1500);
   return;
 }
 container.dataset.processingState = processing ? state : '';
 container.innerHTML=`<section class="panel"><div class="panel-heading"><h2>${esc(session.name)}</h2>${pill(session.status)}</div>${session.status==='processing'||session.status==='queued'?processingPanel(session):`<p class="caption">${esc(session.error||'Audio is saved and ready for analysis.')}</p>`}${session.duration_seconds?`<audio class="audio-player" controls src="/api/sessions/${id}/audio"></audio>`:''}<div class="toolbar">${['uploaded','interrupted','failed'].includes(session.status)?'<button id="retry-analysis" class="primary">Analyse saved audio</button>':''}<button class="danger" id="delete-session">Remove session</button></div></section>`;
 if($('#retry-analysis'))$('#retry-analysis').onclick=async()=>{try{await api(`/api/sessions/${id}/analyse`,{method:'POST',body:'{}'});showSession(id);}catch(e){toast(e.message,true);}};
 $('#delete-session').onclick=async()=>{await api(`/api/sessions/${id}`,{method:'DELETE'});selectedSession=null;renderAnalyse();};
 if(['queued','processing','recording'].includes(session.status))pollTimer=setTimeout(()=>showSession(id).catch(e=>toast(e.message,true)),1500);
}
const timelineLeft = 100;
const timelineWidth = 780;

function timeline(result){
 const duration=result.duration_samples,width=900,left=timelineLeft,inner=timelineWidth,ids=[...new Set(result.speakers.map(s=>s.speaker_id))];const rows=['Waveform','Speech',...ids,'Vocal emotion'];const height=45+rows.length*36;
 let svg=`<svg class="timeline" id="result-timeline" viewBox="0 0 ${width} ${height}" role="img" aria-label="Aligned waveform, detected speech, speaker activity and emotion timeline">`;
 rows.forEach((r,i)=>{const y=28+i*36;svg+=`<text x="0" y="${y+5}" fill="#455a76" font-size="10">${esc(r)}</text><line x1="${left}" x2="${left+inner}" y1="${y}" y2="${y}" stroke="#e1eaf6"/>`;});
 const x=p=>left+inner*p/duration;
 result.waveform.forEach(w=>{svg+=`<line x1="${x(w.sample)}" x2="${x(w.sample)}" y1="${28-w.max*14}" y2="${28-w.min*14}" stroke="#174bb8" stroke-width="1"/>`;});
 const bars=(arr,row,colour)=>arr.forEach(w=>{svg+=`<rect x="${x(w.start_sample)}" y="${16+row*36}" width="${inner*(w.end_sample-w.start_sample)/duration}" height="24" rx="3" fill="${typeof colour==='function'?colour(w):colour}"><title>${esc(w.label||w.speaker_id||'speech')} · ${(w.start_sample/16000).toFixed(2)}–${(w.end_sample/16000).toFixed(2)}s</title></rect>`;});
 bars(result.speech,1,'#a7c3f4');ids.forEach((id,i)=>bars(result.speakers.filter(s=>s.speaker_id===id),i+2,['#3b6fc7','#549994','#7969a8','#a97f51'][i%4]));bars(result.emotion_timeline||result.emotions,rows.length-1,w=>colours[w.label]||'#ddd');
 for(let i=0;i<=6;i++)svg+=`<text x="${left+inner*i/6}" y="${height-4}" fill="#52647c" font-size="9" text-anchor="middle">${clock(duration/16000*i/6)}</text>`;
 return svg+`<line id="timeline-playhead" x1="${left}" x2="${left}" y1="9" y2="${height-18}" aria-hidden="true" /></svg>`;
}

function vocalCuesPanel() {
  return `<section class="vocal-cues" aria-labelledby="vocal-cues-heading">
    <div class="panel-heading"><h3 id="vocal-cues-heading">Vocal cues at the playhead</h3><span class="badge" id="cue-time">0:00.0</span></div>
    <div class="cue-grid" aria-live="off">
      <div><small>Model estimate</small><strong id="cue-expression">—</strong></div>
      <div><small>Pitch</small><strong id="cue-pitch">—</strong><div class="cue-meter" aria-hidden="true"><i id="cue-pitch-bar"></i></div></div>
      <div><small>Relative loudness</small><strong id="cue-level">—</strong><div class="cue-meter" aria-hidden="true"><i id="cue-level-bar"></i></div></div>
    </div>
    <p class="caption">Pitch and loudness describe the recording. The expression estimate comes from the voice model.</p>
  </section>`;
}

function bindResultVisuals(result) {
  const player = $('#session-player');
  const graph = $('#result-timeline');
  const playhead = $('#timeline-playhead');
  const timeLabel = $('#cue-time');
  const estimate = $('#cue-expression');
  const pitchValue = $('#cue-pitch');
  const pitchBar = $('#cue-pitch-bar');
  const levelValue = $('#cue-level');
  const levelBar = $('#cue-level-bar');
  const trace = result.acoustics?.trace || [];
  const expressions = result.emotion_timeline || result.emotions || [];
  const rate = result.sample_rate;
  const duration = result.duration_samples / rate;
  const clamp = value => Math.min(1, Math.max(0, value));

  function meter(value, output, bar, unit, low, high, missing) {
    const available = Number.isFinite(value);
    output.textContent = available ? `${fixed(value, 1)} ${unit}` : missing;
    bar.style.width = available ? `${100 * clamp((value - low) / (high - low))}%` : '0%';
  }
  function update() {
    const time = Math.min(player.currentTime, duration);
    const playheadSample = Math.round(time * rate);
    const sample = Math.min(result.duration_samples - 1, playheadSample);
    const atPlayhead = interval => interval.start_sample <= sample && sample < interval.end_sample;
    const missing = (result.gaps || []).some(atPlayhead);
    const expression = missing ? 'missing_audio' : expressions.find(atPlayhead)?.label ||
      (result.speech.some(atPlayhead) ? 'insufficient_evidence' : 'no_speech');
    const frame = missing ? null : acousticFrameAt(trace, sample, Math.round(rate * .075));
    const x = timelineLeft + timelineWidth * clamp(time / duration);
    playhead.setAttribute('x1', x);
    playhead.setAttribute('x2', x);
    const tenths = Math.floor(playheadSample * 10 / rate);
    timeLabel.textContent = `${clock(tenths / 10)}.${tenths % 10}`;
    const label = nice(expression);
    estimate.textContent = label[0].toUpperCase() + label.slice(1);
    estimate.style.setProperty('--cue-colour', colours[expression] || '#cbd6ea');
    meter(frame?.pitch_hz, pitchValue, pitchBar, 'Hz', 75, 500, frame ? 'No voiced pitch' : 'Unavailable');
    meter(frame?.dbfs, levelValue, levelBar, 'dBFS', -80, 0, 'Unavailable');
  }
  graph.onclick = event => {
    const matrix = graph.getScreenCTM();
    if (!matrix) return;
    const point = graph.createSVGPoint();
    point.x = event.clientX;
    point.y = event.clientY;
    const x = point.matrixTransform(matrix.inverse()).x;
    player.currentTime = clamp((x - timelineLeft) / timelineWidth) * duration;
    update();
  };
  document.querySelectorAll('[data-seek]').forEach(row => {
    row.onclick = () => {
      player.currentTime = Number(row.dataset.seek);
      update();
      player.play().catch(() => {});
    };
  });
  player.addEventListener('timeupdate', update);
  player.addEventListener('seeked', update);
  update();
  return bindPlaybackSpectrum(player, $('#playback-spectrum'), $('#playback-spectrum-status'));
}
function acousticPlot(trace,key,min,max,colour){const length=trace.length?trace[trace.length-1].sample:1;trace=trace.filter((_,i)=>i%Math.max(1,Math.ceil(trace.length/1500))===0);const points=trace.map(p=>p[key]==null?null:[p.sample/Math.max(length,1)*880+10,130-(p[key]-min)/(max-min)*115]);let path='',active=false;for(const p of points){if(!p){active=false;continue;}path+=`${active?'L':'M'}${p[0].toFixed(1)},${p[1].toFixed(1)} `;active=true;}return `<svg class="plot" viewBox="0 0 900 150" role="img" aria-label="${esc(key)} over recording time"><line x1="0" x2="900" y1="130" y2="130" stroke="#e7eee9"/><path d="${path}" fill="none" stroke="${colour}" stroke-width="1.7"/><text x="5" y="12" fill="#7d9485" font-size="10">${max} ${key==='pitch_hz'?'Hz':'dBFS'}</text><text x="5" y="147" fill="#7d9485" font-size="10">${min}</text></svg>`;}
function previewModelPanel(result){
 if(result.model_profile!=='language-preview-v1')return '';
 const model=result.model_manifest.ser_selection,clip=result.whole_clip_emotion,summary=model.validation_summary;
 const scores=clip?['neutral','happy','sad','angry'].map((label,index)=>`<div class="preview-score"><span><i class="class-dot" style="background:${colours[label]}"></i>${nice(label)}</span><meter min="0" max="1" value="${clip.scores[index]}"></meter><b>${pct(clip.scores[index])}</b></div>`).join(''):'';
 return `<div class="preview-model-card"><div class="panel-heading"><div><div class="eyebrow">${esc(names[result.language])} · MODEL PREVIEW</div><h3>${clip?nice(clip.label):'Expression timeline below'}</h3></div><span class="badge">XLS-R · language-specific</span></div>${clip?`<p class="caption">Whole short recording · model score ${fixed(clip.score,3)} · uncalibrated, not an accuracy percentage</p><div class="preview-score-grid">${scores}</div>`:''}${summary?`<details class="preview-quality"><summary>Saved validation performance · separate from this recording</summary><div class="stats spaced-small">${stat('Accuracy',pct(summary.accuracy_mean),`± ${fixed(summary.accuracy_sd*100,1)} percentage points`)}${stat('Macro F1',pct(summary.macro_f1_mean),`± ${fixed(summary.macro_f1_sd*100,1)} percentage points`)}${stat('Validation clips',model.validation_clips,'Three training seeds on one fixed cohort')}${stat('Status','Preview','Independent conversation confirmation pending',true)}</div><p class="caption">${esc(model.quality_note)}. These development results are not this recording’s accuracy.</p></details>`:''}</div>`;
}
function renderResult(session,result){
 const m=result.metrics,ac=result.acoustics,id=session.id;$('#session-content').innerHTML=`<section class="panel"><div class="panel-heading"><div><h2>${esc(session.name)}</h2><p class="caption">${names[session.language]} · ${clock(m.duration_seconds)} · final analysis</p></div>${pill(result.status)}</div>${previewModelPanel(result)}<audio id="session-player" class="audio-player" controls src="/api/sessions/${id}/audio"></audio>${signalMonitor('playback', 'Press play')}<div class="toolbar spaced"><a class="button primary" href="/api/sessions/${id}/export/report" target="_blank">Open report ↗</a><a class="button" href="/api/sessions/${id}/export/json">JSON</a><a class="button" href="/api/sessions/${id}/export/csv">CSV</a></div><div class="inline-links">${Object.entries(result.figures||{}).filter(([,stem])=>stem).map(([label,stem])=>artifact(stem+'.svg',label+' SVG')+' · '+artifact(stem+'.png','300 dpi PNG')).join(' · ')}</div><div class="stats spaced">${stat('Detected speech',`${fixed(m.speech_seconds,1)} s`,`${fixed(m.non_speech_seconds,1)} s valid non-speech`)}${stat('Speakers',m.speaker_count,'Anonymous labels within this recording')}${stat('Overlap',`${fixed(m.overlap_seconds,2)} s`,'Concurrent detected speaker activity')}${stat('Emotion coverage',pct(m.emotion.coverage),'Fraction of detected speech with evidence')}</div>${timeline(result)}<div class="legend">${Object.entries(colours).map(([k,c])=>`<span><i class="class-dot" style="background:${c}"></i>${nice(k)}</span>`).join('')}</div><p class="caption">Click the timeline to seek. Neutral is a trained class. Unknown and insufficient evidence remain separate. Missing audio is excluded from valid duration.</p>${vocalCuesPanel()}${result.warnings.map(w=>`<div class="notice">${esc(nice(w.module))}: ${esc(w.message)}</div>`).join('')}</section><div class="grid-two equal"><section class="panel"><div class="panel-heading"><h2>Speaker measurements</h2><small>INTERVAL-BASED</small></div>${m.speakers.length?m.speakers.map(s=>`<div class="spaced"><h3>${esc(s.speaker_id)}</h3><p class="caption">${fixed(s.speech_seconds,2)}s activity · ${pct(s.speaking_share)} speaking share · ${s.turn_count} turns · ${s.pause_count} pauses</p><div class="emotion-grid spaced">${Object.entries(s.emotion.seconds_by_label).map(([k,v])=>`<span><i class="class-dot" style="background:${colours[k]}"></i>${k} ${fixed(v,1)}s</span>`).join('')}</div><p class="caption">${pct(s.emotion.coverage)} emotion coverage · ${s.words_per_speech_minute?fixed(s.words_per_speech_minute,1)+' words per speech minute':'Speaking rate unavailable'}<br>${esc(s.rate_quality)}</p></div>`).join(''):'<div class="empty">No voice attribution available.</div>'}<p class="caption">Speaking share divides each voice’s activity by summed speaker time. Occupancy uses valid recording duration; overlapping activity can count for both voices.</p></section><section class="panel"><div class="panel-heading"><h2>Transcript</h2><small>PRETRAINED ASR</small></div><div class="transcript">${(result.transcript?.display_segments||result.transcript?.segments||[]).map(s=>`<button type="button" class="transcript-row" data-seek="${s.start_sample/16000}"><small>${clock(s.start_sample/16000)} · ${esc(s.speaker_id||'unattributed')}</small>${esc(s.text)}</button>`).join('')||'<div class="empty">No transcript available.</div>'}</div></section></div>${ac?`<section class="panel spaced"><div class="panel-heading"><h2>Acoustic measurements</h2><small>RELATIVE SIGNAL MEASURES</small></div><div class="grid-two equal"><div><h3>Pitch · valid voiced frames</h3>${acousticPlot(ac.trace,'pitch_hz',75,500,'#4d947b')}<p class="caption">Median ${fixed(ac.pitch_median_hz,1)} Hz · IQR ${fixed(ac.pitch_iqr_hz,1)} Hz · ${pct(ac.voiced_coverage)} voiced-frame coverage</p></div><div><h3>Energy · dBFS</h3>${acousticPlot(ac.trace,'dbfs',-120,0,'#9baf79')}<p class="caption">Recording-relative amplitude; microphone gain affects these values.</p></div></div><p class="caption">${esc(ac.definition)}</p></section>`:''}<section class="panel spaced"><div class="panel-heading"><h2>Processing evidence</h2><small>${fixed(result.timing.total_seconds,2)}s processing · ${fixed(result.timing.real_time_factor,2)}× real-time factor</small></div><div class="toolbar">${Object.entries(result.stage_status).map(([k,v])=>`<span class="badge">${nice(k)} · ${nice(v)}</span>`).join('')}</div><p class="caption">${esc(result.timing.scope)}. Provisional capture output is replaced by this saved analysis.</p><details class="code"><summary>Model provenance and quality details</summary><pre>${esc(JSON.stringify({model_manifest:result.model_manifest,timing:result.timing,gaps:result.gaps},null,2))}</pre></details></section>`;
 releaseResult = bindResultVisuals(result);
}

async function startCapture(){
 if(recording||captureSetup)return;$('#start-live').disabled=true;lockCaptureInputs(true);captureSetup={};
 const stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,noiseSuppression:false,autoGainControl:false}});captureSetup.stream=stream;const context=new AudioContext();captureSetup.context=context;await context.audioWorklet.addModule('/static/worklet.js');const source=context.createMediaStreamSource(stream),node=new AudioWorkletNode(context,'capture-processor');captureSetup.source=source;captureSetup.node=node;
 const session=await api('/api/sessions',{method:'POST',body:JSON.stringify({name:$('#session-name').value||'Microphone conversation',language:$('#language').value,source:'microphone',model_profile:$('#model-profile').value})});
 const ws=new WebSocket(`${location.protocol==='https:'?'wss:':'ws:'}//${location.host}/api/sessions/${session.id}/live`);ws.binaryType='arraybuffer';recording={stream,context,source,node,ws,session,offset:0,seq:0,pending:0,stopping:false,ready:false};
 captureSetup=null;
 $('#live-state').innerHTML=`<div class="live-banner"><div class="eyebrow">LIVE · PROVISIONAL</div><strong id="live-clock">Connecting…</strong><div class="live-meter"><i id="level"></i></div>${signalMonitor('live', 'Waiting for audio')}<p id="live-speech">Waiting for audio</p><p id="live-emotion">Vocal expression: waiting for sufficient evidence</p><p>Speaker attribution and transcription: pending final analysis.</p><button id="stop-live" class="danger">■ Stop and reconcile</button></div>`;$('#stop-live').onclick=stopCapture;
 ws.onopen=()=>ws.send(JSON.stringify({type:'start',sample_rate:context.sampleRate}));
 ws.onmessage=e=>{const message=JSON.parse(e.data);if(!recording)return;if(message.type==='ready'){
   recording.ready=true;source.connect(node);node.connect(context.destination);
   try {
     recording.stopSpectrum = connectSpectrum(context, source, $('#live-spectrum'));
     $('#live-spectrum-status').textContent = 'Live microphone';
   } catch {
     $('#live-spectrum-status').textContent = 'Spectrum unavailable';
   }
 }if(message.type==='ack'){recording.pending=Math.max(0,recording.pending-1);$('#live-clock').textContent=clock(message.end_sample/16000);$('#level').style.width=`${Math.min(100,message.rms*350)}%`;}if(message.type==='speech.start')$('#live-speech').textContent='Speech detected';if(message.type==='speech.end')$('#live-speech').textContent='Pause detected';if(message.type==='emotion')$('#live-emotion').textContent=`Vocal expression: ${nice(message.label)}${message.score?` · model score ${fixed(message.score,2)}`:''} · speaker unattributed`;if(message.type==='error'){toast(message.message,true);cleanupCapture();}if(message.type==='saved'){selectedSession=session.id;cleanupCapture();renderAnalyse().catch(e=>toast(e.message,true));}};
 ws.onerror=()=>toast('Microphone connection failed. Saved audio, if any, will be reconciled.',true);
 ws.onclose=()=>{if(recording){selectedSession=session.id;cleanupCapture();renderAnalyse().catch(e=>toast(e.message,true));}};
 node.port.onmessage=e=>{if(e.data==='stopped'){if(ws.readyState===WebSocket.OPEN)ws.send(JSON.stringify({type:'stop'}));return;}const capture=recording;if(!capture||!capture.ready||ws.readyState!==WebSocket.OPEN)return;if(capture.pending>80||ws.bufferedAmount>4*1024*1024){toast('Capture stopped because processing could not keep up. The saved prefix will be analysed.',true);stopCapture();return;}const samples=e.data,buffer=new ArrayBuffer(16+samples.length*2),view=new DataView(buffer);view.setUint32(0,capture.seq++,true);view.setBigUint64(4,BigInt(capture.offset),true);view.setUint32(12,samples.length*2,true);for(let i=0;i<samples.length;i++)view.setInt16(16+2*i,Math.round(Math.max(-1,Math.min(1,samples[i]))*32767),true);capture.offset+=samples.length;capture.pending++;ws.send(buffer);};
}
function stopCapture() {
  if (!recording || recording.stopping) return;
  recording.stopping = true;
  recording.stopSpectrum?.();
  recording.stopSpectrum = undefined;
  $('#live-spectrum-status').textContent = 'Capture stopped';
  recording.node.port.postMessage('stop');
  recording.stream.getTracks().forEach(track => track.stop());
  if ($('#stop-live')) {
    $('#stop-live').disabled = true;
    $('#stop-live').textContent = 'Saving and reconciling…';
  }
}
function cleanupCapture(){const r=recording||captureSetup;recording=null;captureSetup=null;if(r){r.stopSpectrum?.();r.stream?.getTracks().forEach(t=>t.stop());r.node?.disconnect();r.source?.disconnect();r.context?.close();if(r.ws&&r.ws.readyState<2)r.ws.close();}lockCaptureInputs(false);if($('#start-live'))$('#start-live').disabled=false;}

async function renderPilot(){
 const version=routeVersion;const [registry,list]=await Promise.all([api('/api/pilot'),api('/api/sessions')]);if(version!==routeVersion)return;
 app.innerHTML=heading('CONTINUOUS CONVERSATION EVALUATION','Conversation pilot','Two conversations per language. Different pairs for development and held-out evaluation.')+`<div class="notice">Real recordings and two independent fluent raters are required. Corpus clips and synthetic sequences cannot substitute for natural conversation evaluation.</div><div class="run-grid">${registry.sessions.map(s=>`<div class="pilot-slot"><div class="slot-id">${s.partition.toUpperCase()}</div><h3>${names[s.language]} · approximately 10 minutes</h3><p>${s.participant_ids.length?esc(s.participant_ids.join(' + ')):'Two anonymous participants to register'}</p>${pill(s.audio_session_id?'in_progress':'needs_input')}<p>${s.audio_session_id?'Recording registered · annotations and evaluation tracked separately':'Recording not supplied'}</p></div>`).join('')}</div><div class="grid-two equal"><section class="panel"><div class="panel-heading"><h2>Register a pilot recording</h2></div><form id="pilot-form" class="annotation-form"><label>Pilot slot<select id="pilot-slot">${registry.sessions.map(s=>`<option value="${s.session_id}">${names[s.language]} · ${s.partition}</option>`).join('')}</select></label><label>Saved audio session<select id="pilot-audio" required><option value="">Select a recording</option>${list.filter(s=>s.duration_seconds&&s.source!=='verification').map(s=>`<option value="${s.id}">${esc(s.name)} · ${names[s.language]}</option>`).join('')}</select></label><label>Anonymous participant 1<input type="text" id="participant-1" placeholder="P001" required></label><label>Anonymous participant 2<input type="text" id="participant-2" placeholder="P002" required></label><p class="caption wide">The same person must stay in one partition across every language. Registration rejects participant leakage. Use participant IDs for the reference speaker labels.</p><button class="primary" type="submit">Save registration</button></form></section><section class="panel"><div class="panel-heading"><h2>Import independent annotations</h2></div><p class="caption">Annotate without viewing predictions. Preserve separate rater_1 and rater_2 files, then import adjudicated truth. Audio boundaries use integer samples at 16 kHz.</p><div class="toolbar spaced"><select id="annotation-session" aria-label="Annotation session"><option value="">Select a recording</option>${list.filter(s=>s.duration_seconds&&s.source!=='verification').map(s=>`<option value="${s.id}">${esc(s.name)}</option>`).join('')}</select><button id="annotation-template">Download template</button></div><label class="upload-zone"><span>▤</span><strong>Import annotation JSON</strong><small>Each revision is preserved with a content identifier.</small><input type="file" id="annotation-file" accept="application/json" hidden></label><p class="caption" id="annotation-feedback"></p></section></div><section class="panel spaced"><div class="panel-heading"><h2>Run the fixed evaluation protocol</h2></div><p class="caption">Requires a completed recording analysis, both nonempty independent annotations and adjudicated truth. Measures VAD, diarization, overlap, transcript error and the 2 × 2 windowing / speaker-context ablation on the same continuous recording.</p><div class="toolbar spaced"><select id="evaluation-slot" aria-label="Pilot evaluation slot">${registry.sessions.map(s=>`<option value="${s.session_id}">${names[s.language]} · ${s.partition}</option>`).join('')}</select><button id="pilot-evaluate" class="primary">Evaluate registered session</button></div><div id="pilot-job"></div></section>`;
 $('#pilot-form').onsubmit=async e=>{e.preventDefault();try{await api('/api/pilot/register',{method:'POST',body:JSON.stringify({session_id:$('#pilot-slot').value,audio_session_id:$('#pilot-audio').value,participant_ids:[$('#participant-1').value.trim(),$('#participant-2').value.trim()]})});toast('Pilot registration saved.');renderPilot();}catch(e){toast(e.message,true);}};
 $('#annotation-template').onclick=()=>{const id=$('#annotation-session').value;if(!id)return toast('Select a saved recording first.',true);window.open(`/api/sessions/${id}/annotation-template`,'_blank');};
 $('#annotation-file').onchange=async e=>{try{const id=$('#annotation-session').value;if(!id)throw new Error('Select the annotation recording first.');const body=JSON.parse(await e.target.files[0].text());const response=await api(`/api/sessions/${id}/annotations`,{method:'POST',body:JSON.stringify(body)});$('#annotation-feedback').textContent=`Saved ${response.role}: ${response.segments} segments, ${response.words} words. Empty templates are not evaluation evidence.`;toast('Annotation revision saved.');}catch(e){toast(e.message,true);}};
 $('#pilot-evaluate').onclick=async()=>{try{const slot=$('#evaluation-slot').value;const job=await api(`/api/pilot/${slot}/evaluate`,{method:'POST'});$('#pilot-job').innerHTML='<p class="caption">Evaluation queued. Results will appear here.</p>';const check=async()=>{if(version!==routeVersion)return;const value=await api(job.poll);if(value.status==='failed'){$('#pilot-job').textContent=value.error;return;}if(value.status==='completed'){$('#pilot-job').innerHTML=`<div class="notice info">Evaluation complete.</div><div class="inline-links">${artifact(`pilot/${slot}/evaluation.json`,'Full measured results')}${artifact(`pilot/${slot}/ablation.csv`,'Ablation table CSV')}</div>`;return;}pollTimer=setTimeout(check,2000);};check().catch(e=>toast(e.message,true));}catch(e){toast(e.message,true);}};
}

function renderEvidence(){
 app.innerHTML=heading('THESIS MATERIAL','Evidence that accumulates with the project','Export figures, tables and measured results without reconstructing the experiments.',`<button class="primary" id="build-thesis">Refresh measured results ↗</button>`)+`<div class="stats">${stat('Research runs',overview.runs.filter(r=>r.purpose==='research').length,'Two classifiers × three seeds')}${stat('Corpus evaluations',overview.evaluation?.results.length||0,'Six runs × two held-out partitions')}${stat('Figure formats','SVG + PNG','Vector and 300 dpi raster exports',true)}${stat('Pilot evidence','Pending','Human recordings and annotations required',true)}</div><section class="panel"><div class="panel-heading"><h2>Results package</h2><small>REPRODUCIBLE ARTIFACTS</small></div><div class="link-grid">${artifact('thesis/MTech_Thesis_Report.docx','MTech thesis report · editable Word','evidence-link')}${artifact('thesis/chapter_evidence.json','Chapter evidence map','evidence-link')}${artifact('thesis/Measured_Results.md','Measured results and thesis narrative','evidence-link')}${artifact('thesis/evidence_index.json','Evidence index and checkpoint findings','evidence-link')}${artifact('datasets/inventory.csv','Dataset inventory · recording, actor, label and split','evidence-link')}${artifact('datasets/exclusions.csv','Exclusion log · classes, silence and duplicates','evidence-link')}${artifact('datasets/class_distribution.svg','Dataset class distributions · SVG','evidence-link')}${artifact('datasets/class_distribution.png','Dataset class distributions · 300 dpi PNG','evidence-link')}${artifact('validation_comparison.csv','Validation model comparison · CSV','evidence-link')}${artifact('selection.json','Frozen architecture and application selection','evidence-link')}${overview.evaluation?artifact(`evaluations/${overview.selection.selection_id.slice(0,16)}/aggregate.csv`,'Held-out English aggregate results · CSV','evidence-link'):''}${artifact('verification/checks.json','Software and scientific verification evidence','evidence-link')}</div></section><section class="panel"><h2>Measured corpus results</h2><div class="spaced">${aggregateTable()}</div>${frozenNote()}<div class="notice">The lower external-corpus scores are part of the findings. No model was selected again after opening the tests. Continuous conversation and cross-language claims await the pilot evaluation.</div></section><section class="panel"><h2>Interpretation and reporting</h2><p class="caption">Report means and sample standard deviations across training seeds. Actor-level bootstrap intervals are stored with each corpus evaluation. Continuous-session frames and overlapping emotion windows are not independent observations.</p><p class="caption">Pretrained VAD, diarization and transcription have evaluation outputs. Learning curves exist only for the two trained emotion heads. Full-system timings and cached-feature classifier timings have separate scopes.</p></section>`;
 $('#build-thesis').onclick=async()=>{try{const r=await api('/api/thesis',{method:'POST',body:'{}'});window.open(r.path,'_blank');toast('Measured results package refreshed.');}catch(e){toast(e.message,true);}};
}

async function route(){
  const target = location.hash.slice(1) || 'analyse';
  if (recording || captureSetup) {
    if (target !== 'analyse') {
      toast('Finish the microphone capture before changing views.');
      location.hash = 'analyse';
    }
    return;
  }
  clearInputPreview();
  clearResult();
  clearTimeout(pollTimer);
  const version = ++routeVersion;
  $('.research-menu').open = false;
  document.querySelectorAll('[data-route]').forEach(link => {
    const active = link.dataset.route === target;
    link.classList.toggle('active', active);
    if (active) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  try {
    if (target === 'analyse') await renderAnalyse();
    else if (target === 'evaluation') await renderEvaluation(version);
    else if (target === 'pilot') await renderPilot();
    else {
      const data = await api('/api/overview');
      if (version !== routeVersion) return;
      overview = data;
      if (target === 'experiments') await renderExperiments();
      else if (target === 'evidence') renderEvidence();
      else renderOverview();
    }
  } catch (error) {
    if (version !== routeVersion) return;
    app.innerHTML = `<section class="panel"><h2>Page could not load</h2><p class="caption">${esc(error.message)}</p><button onclick="location.reload()">Reload page</button></section>`;
    toast(error.message, true);
  }
}
window.addEventListener('hashchange',route);window.addEventListener('beforeunload',e=>{if(recording||captureSetup?.stream){e.preventDefault();e.returnValue='';}});route();
