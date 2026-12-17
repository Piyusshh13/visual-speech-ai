'use strict';
const $ = id => document.getElementById(id);
let config=null, stream=null, recorder=null, selected=null, url=null, busy=false, recording=false, opening=false, timer=null, stopTimer=null, start=0, duration=null, revision=0;
const video=$('video');
let rawTranscript='', refinedTranscript='', refining=false;
let apiOnline = false;
let checkingConnection = false;

const HEALTH_CHECK_INTERVAL = 3000;
const HEALTH_CHECK_TIMEOUT = 2500;
function status(message,error=false){$('status').textContent=message;$('status').classList.toggle('error',error);}
function controls() {
    const locked = busy || recording || opening || refining;
    const unavailable = !apiOnline || !config;

    $('camera').disabled = locked || unavailable;

    $('upload').disabled = locked || unavailable;

    document.querySelector('label[for=upload]')
        .classList.toggle('disabled', locked || unavailable);

    $('record').disabled = locked || !stream || unavailable;

    $('stop').disabled = !recording;

    $('reset').disabled = locked;

    $('predict').disabled =
        locked || !selected || unavailable;

    $('refine').disabled =
        locked || !rawTranscript || unavailable;

    $('copyRefined').disabled = !refinedTranscript;
}
function release(){if(stream){stream.getTracks().forEach(t=>t.stop());stream=null;}video.srcObject=null;}
function clearPreview(){release();if(url)URL.revokeObjectURL(url);url=null;video.removeAttribute('src');video.load();video.style.display='none';$('placeholder').hidden=false;selected=null;duration=null;}
function clearRefinement(){refinedTranscript='';$('refinedTranscript').textContent='Generate a transcript, then refine it with AI.';$('copyRefined').disabled=true;$('refineMetrics').hidden=true;$('llmModel').textContent='—';$('llmTime').textContent='—';refineStatus('');}
function refineStatus(message,error=false){$('refineStatus').textContent=message;$('refineStatus').classList.toggle('error',error);}
function clearResult(){rawTranscript='';clearRefinement();$('refine').disabled=true;$('transcript').textContent='Your transcript will appear here.';$('copy').disabled=true;$('metrics').replaceChildren();$('stages').textContent='No prediction yet.';}
function reset(){revision++;clearPreview();clearResult();$('upload').value='';$('timer').textContent='0.0 s';status('');controls();}
async function api(path,options){const response=await fetch(path,options);const data=await response.json().catch(()=>null);if(!response.ok)throw new Error(typeof data?.detail==='string'?data.detail:`Request failed (${response.status})`);if(!data)throw new Error('Invalid server response');return data;}
async function checkServer(path) {
    const controller = new AbortController();

    const timeout = setTimeout(
        () => controller.abort(),
        HEALTH_CHECK_TIMEOUT
    );

    try {
        return await api(path, {
            signal: controller.signal,
            cache: 'no-store'
        });
    } finally {
        clearTimeout(timeout);
    }
}

async function connect() {
    // Prevent overlapping health checks
    if (checkingConnection) return;

    checkingConnection = true;

    const wasOnline = apiOnline;

    try {
        const health = await checkServer('/health');

        if (
            health.status !== 'healthy' ||
            health.model_loaded !== true
        ) {
            throw new Error('Model is not ready');
        }

        // Fetch configuration on initial connection
        // or after recovering from a disconnection
        if (!apiOnline || !config) {
            config = await checkServer('/config');
        }

        apiOnline = true;

        $('connection').textContent =
            `API connected · ${config.device.toUpperCase()}`;

        $('connection').className = 'online';

        $('limits').textContent =
            `Up to ${config.max_video_duration} seconds · ` +
            `${config.max_file_size_mb} MB · ` +
            `${config.device.toUpperCase()} · English`;

        if (!wasOnline && !busy && !recording &&
            !refining && !opening) {
            status('AI server connected. Ready to use.');
        }

    } catch (error) {
        apiOnline = false;

        $('connection').textContent = 'Waiting for AI server...';

        $('connection').className = 'offline';

        $('limits').textContent =
            'Server unavailable or models initializing...';

        if (!busy && !recording && !refining && !opening) {
            status(
                'Waiting for the server. Retrying automatically...',
                false
            );
        }

    } finally {
        checkingConnection = false;
        controls();
    }
}
function preview(file){clearPreview();clearResult();selected=file;url=URL.createObjectURL(file);video.src=url;video.controls=true;video.style.display='block';$('placeholder').hidden=true;status(`${file.name} · ${(file.size/1048576).toFixed(2)} MB. Ready for server validation.`);controls();}
video.addEventListener('loadedmetadata',()=>{if(!selected)return;duration=Number.isFinite(video.duration)?video.duration:null;if(duration!==null){$('timer').textContent=`${duration.toFixed(1)} s`;if(duration>config.max_video_duration+0.04){selected=null;status('Video exceeds the duration limit. Choose a shorter clip.',true);controls();}}});
$('upload').addEventListener('change',()=>{const file=$('upload').files[0];if(!file||!apiOnline||!config)return;if(!/\.(mp4|webm|mov|avi)$/i.test(file.name)||file.size>config.max_file_size_mb*1048576||!file.size){status('Choose a nonempty supported video within the size limit.',true);return;}preview(file);});
$('camera').onclick=async()=>{reset();opening=true;controls();try{if(!navigator.mediaDevices?.getUserMedia||!window.MediaRecorder)throw new Error('Camera recording requires a supported browser on localhost or HTTPS.');stream=await navigator.mediaDevices.getUserMedia({audio:false,video:{width:{ideal:1280},height:{ideal:720},facingMode:'user'}});video.srcObject=stream;video.controls=false;video.style.display='block';$('placeholder').hidden=true;await video.play();status('Camera ready. Keep your face clearly visible.');}catch(e){clearPreview();status(e.message,true);}finally{opening=false;controls();}};
$('record').onclick=()=>{if(!apiOnline||!stream)return;try{const mime=['video/webm;codecs=vp8','video/webm','video/mp4'].find(t=>MediaRecorder.isTypeSupported(t));recorder=mime?new MediaRecorder(stream,{mimeType:mime}):new MediaRecorder(stream);const chunks=[];recorder.ondataavailable=e=>{if(e.data.size)chunks.push(e.data);};recorder.onerror=()=>{clearInterval(timer);clearTimeout(stopTimer);recording=false;clearPreview();status('Recording failed.',true);controls();};recorder.onstop=()=>{clearInterval(timer);clearTimeout(stopTimer);recording=false;const type=recorder.mimeType||chunks[0]?.type||'video/webm';const ext=type.includes('mp4')?'mp4':'webm';const file=new File(chunks,`recording.${ext}`,{type});if(file.size&&file.size<=config.max_file_size_mb*1048576)preview(file);else{clearPreview();status('Recording is empty or too large.',true);}controls();};recorder.start();recording=true;start=performance.now();timer=setInterval(()=>{$('timer').textContent=`${((performance.now()-start)/1000).toFixed(1)} s`;},100);stopTimer=setTimeout(stopRecording,Math.max(100,config.max_video_duration*1000-250));status('Recording without audio…');controls();}catch(e){status(e.message,true);}};
function stopRecording(){if(recorder?.state==='recording')recorder.stop();$('stop').disabled=true;}
$('stop').onclick=stopRecording;$('reset').onclick=reset;
function metric(label,value){const el=document.createElement('div');el.className='metric';const name=document.createElement('span');name.textContent=label;const val=document.createElement('strong');val.textContent=value;el.append(name,val);$('metrics').append(el);}
const fmt=(v,s='')=>typeof v==='number'&&Number.isFinite(v)?`${v.toFixed(2)}${s}`:'—';
function render(r){rawTranscript=typeof r.prediction==='string'?r.prediction.trim():'';$('transcript').textContent=rawTranscript||'(No speech recognized)';$('copy').disabled=!rawTranscript;$('metrics').replaceChildren();[['Device',r.device||'—'],['Video duration',fmt(r.video_duration,' s')],['Total processing',fmt(r.total_latency,' s')],['Model inference',fmt(r.inference_time,' s')],['Preprocessing',fmt(r.preprocessing_time,' s')],['Detection scale',r.scale??'—'],['Landmark stride',r.stride??'—'],['Detection calls',r.detection_calls??'—'],['Real-time factor',fmt(r.real_time_factor,'×')],['Frames',r.frames??'—']].forEach(([k,v])=>metric(k,v));$('stages').replaceChildren();for(const [name,value] of Object.entries(r.timings||{})){if(typeof value!=='number')continue;const stage=document.createElement('div');stage.className='stage';const row=document.createElement('div');const label=document.createElement('span');label.textContent=name.replaceAll('_',' ');const time=document.createElement('span');time.textContent=fmt(value,' s');row.append(label,time);const track=document.createElement('div');track.className='track';const fill=document.createElement('div');fill.className='fill';fill.style.width=`${Math.min(100,Math.max(0,value/(r.total_latency||1)*100))}%`;track.append(fill);stage.append(row,track);$('stages').append(stage);}}
$('predict').onclick=async()=>{if(!apiOnline||!selected||busy||refining||recording||opening)return;busy=true;clearResult();controls();const begin=performance.now();const tick=()=>status(`Processing video… ${((performance.now()-begin)/1000).toFixed(1)} s elapsed`);tick();const interval=setInterval(tick,200);try{const form=new FormData();form.append('file',selected);const result=await api('/predict',{method:'POST',body:form});render(result);status(`Completed in ${((performance.now()-begin)/1000).toFixed(2)} s (browser elapsed time).`);}catch(e){status(e.message,true);}finally{clearInterval(interval);busy=false;controls();}};
$('copy').onclick=async()=>{try{await navigator.clipboard.writeText($('transcript').textContent);status('Transcript copied.');}catch{status('Clipboard unavailable. Select and copy the transcript manually.',true);}};
$('refine').onclick=async()=>{
    if(!apiOnline||!rawTranscript||busy||refining||recording||opening)return;
    refining=true;
    clearRefinement();
    controls();
    $('refine').textContent='Refining…';
    $('refinedTranscript').textContent='Refining transcript…';
    refineStatus('Sending transcript to Groq…');
    const begin=performance.now();
    try{
        const result=await api('/refine',{
            method:'POST',
            headers:{'Content-Type':'application/json'},
            body:JSON.stringify({transcript:rawTranscript})
        });
        if(typeof result.refined_transcript!=='string'||!result.refined_transcript.trim())throw new Error('AI returned an empty or invalid transcript.');
        refinedTranscript=result.refined_transcript.trim();
        $('refinedTranscript').textContent=refinedTranscript;
        $('llmModel').textContent=result.model||'—';
        const latency=[result.refinement_time,result.latency,result.latency_seconds,result.llm_latency].find(v=>typeof v==='number'&&Number.isFinite(v)&&v>=0);
        $('llmTime').textContent=latency===undefined?`${((performance.now()-begin)/1000).toFixed(2)} s (browser)`:fmt(latency,' s');
        $('refineMetrics').hidden=false;
        refineStatus('Refinement completed. Compare with the original transcript.');
    }catch(e){
        $('refinedTranscript').textContent='Refinement unavailable. Your original transcript is preserved.';
        refineStatus(`${e.message} You can retry.`,true);
    }finally{
        refining=false;
        $('refine').textContent='✦ Refine with AI';
        controls();
    }
};
$('copyRefined').onclick=async()=>{
    if(!refinedTranscript)return;
    try{await navigator.clipboard.writeText(refinedTranscript);refineStatus('Refined transcript copied.');}
    catch{refineStatus('Clipboard unavailable. Select and copy the text manually.',true);}
};
window.addEventListener('pagehide',()=>{release();if(url)URL.revokeObjectURL(url);});
controls();
connect();
setInterval(connect, HEALTH_CHECK_INTERVAL);
