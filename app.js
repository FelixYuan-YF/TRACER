'use strict';
const $ = selector => document.querySelector(selector);
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const mobileMedia = matchMedia('(pointer: coarse), (max-width: 700px)');
const connection = navigator.connection || navigator.mozConnection || navigator.webkitConnection;
const constrainedNetwork = () => Boolean(connection?.saveData || /^(slow-2g|2g|3g)$/.test(connection?.effectiveType || ''));
const hero = $('#hero-video'), pairButton = $('#pair-play'), heroButton = $('#hero-play');
let baseline = $('#baseline-video'), ours = $('#ours-video');
let scenes = [], activeScene, activeRecord, desiredPlayback = false, selection = 0, duration = 0, results;
let model = 'hyworld', demoModel = 'hyworld', comparisonNearby = false, comparisonVisible = false;
let buffering = false, warmTimer = 0, intentTimer = 0, lastTimeUpdate = 0, frameHandle = 0;
let heroIntent = 0, heroRequested = false, heroAutomatic = false, heroManuallyPaused = false, heroAutoplayBlocked = false, heroController;
let pairIntent = 0, pairAutomatic = false, pairManuallyPaused = false, pairAutoplayBlocked = false, pairCompleted = false, pairController;
let heroVisible = false, heroLoadFailed = false, pairLoadFailed = false;
let visibilityFrame = 0;
let scrubState, seekSerial = 0, seekController;
const pool = new Map();
const modelLabels = { hyworld: 'HY-World 1.5', lingbot13: 'LingBot 1.3B', lingbot14: 'LingBot 14B', matrix: 'Matrix-Game 2.0' };
const quantizerOrder = ['GPTQ', 'TurboBoA', 'SVDQuant', 'DVD-Quant'];
const formatTime = seconds => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2,'0')}`;
const idle = callback => 'requestIdleCallback' in window ? requestIdleCallback(callback, {timeout: 1500}) : setTimeout(callback, 200);
function setPlaying(button, state, subject) {
  button.classList.toggle('playing', state);
  button.setAttribute('aria-label', `${state ? 'Pause' : 'Play'} ${subject}`);
}
function setPairLoading(value, message = 'Loading the paired videos…') {
  pairButton.classList.toggle('loading', value);
  if (value) { pairButton.setAttribute('aria-busy','true'); pairButton.setAttribute('aria-label','Cancel video loading'); }
  else pairButton.removeAttribute('aria-busy');
  $('#video-status').textContent = value ? message : '';
}
function pausePair(manual = false) {
  if(manual)pairManuallyPaused=true;
  pairIntent++;pairController?.abort();pairController=undefined;
  desiredPlayback = false; buffering = false;
  cancelAnimationFrame(frameHandle);frameHandle=0;
  baseline.pause(); ours.pause();
  setPairLoading(false);setPlaying(pairButton, false, 'both videos');
}
const automaticPlaybackAllowed = () => !reducedMotion.matches && !connection?.saveData;
function sufficientlyVisible(element, fraction = .45) {
  const rect=element.getBoundingClientRect();
  const viewport=document.fullscreenElement?null:window.visualViewport;
  const left=viewport?.offsetLeft||0, viewportTop=viewport?.offsetTop||0;
  const viewportWidth=viewport?.width||innerWidth, bottom=viewportTop+(viewport?.height||innerHeight);
  const top=document.fullscreenElement?0:Math.max(viewportTop,Math.min(bottom,$('.site-header')?.getBoundingClientRect().bottom||0));
  if(rect.width<=0||rect.height<=0||bottom<=top)return false;
  const width=Math.max(0,Math.min(rect.right,left+viewportWidth)-Math.max(rect.left,left));
  const height=Math.max(0,Math.min(rect.bottom,bottom)-Math.max(rect.top,top));
  const available=Math.min(rect.width,viewportWidth)*Math.min(rect.height,bottom-top);
  return available>0 && width*height/available>=fraction;
}
function pairMayPlay() {
  return !document.hidden && sufficientlyVisible($('#comparison-player'),pairAutomatic?.45:.01) && (!pairAutomatic||automaticPlaybackAllowed());
}
function stopInactiveRecord(record) {
  if(record!==activeRecord||!desiredPlayback||!pairMayPlay())record.videos.forEach(video=>video.pause());
}
function maybePlayPair() {
  if(activeRecord&&comparisonVisible&&!scrubState&&!desiredPlayback&&!pairManuallyPaused&&!pairAutoplayBlocked&&!pairLoadFailed&&!pairCompleted&&automaticPlaybackAllowed()&&!document.hidden)playPair(undefined,true);
}
function releaseRecord(record) {
  for (const video of record.videos) { video.dispatchEvent(new Event('mediacancel'));video.pause();video.removeAttribute('src');video.preload='none';video.load(); }
  pool.delete(record.scene.id);
}
const bufferedWindow = record => record.videos.every(video => video.readyState>=2 && video.buffered.length && video.buffered.end(video.buffered.length-1)>=Math.min(video.duration,record.scene.duration)-.15);
function trimPool(protectedId) {
  while (pool.size > (mobileMedia.matches?2:3)) {
    const candidate = [...pool.values()].filter(record => record !== activeRecord && record.scene.id !== protectedId).sort((a,b) => a.touched-b.touched)[0];
    if (!candidate) break;
    releaseRecord(candidate);
  }
}
function getRecord(scene) {
  let record = pool.get(scene.id);
  if (record) {record.touched=performance.now();return record;}
  record = { scene, touched: performance.now(), videos: [scene.baseline,scene.tracer].map((source,index) => {
    const video = document.createElement('video');
    video.muted=true;video.defaultMuted=true;video.playsInline=true;video.preload='none';video.poster=source.poster;
    video.setAttribute('aria-label', index ? 'Same quantizer with TRACER' : 'Quantized baseline video');
    video.dataset.src=source.video;
    video.addEventListener('waiting', () => handleBuffering(video));
    video.addEventListener('canplay', () => resumeBufferedPair(video));
    video.addEventListener('ended', () => { if(video===baseline||video===ours){pairCompleted=true;pausePair();} });
    video.addEventListener('play', () => {if((video!==baseline&&video!==ours)||!desiredPlayback||!pairMayPlay())video.pause();});
    video.addEventListener('timeupdate', () => {if(video===baseline) updateTime();});
    video.addEventListener('error', () => {if(video===baseline||video===ours){pairLoadFailed=true;pausePair();$('#video-status').textContent='This video could not load. Press play to try again.';}});
    return video;
  }) };
  pool.set(scene.id,record);trimPool(scene.id);return record;
}
function startLoading(video, mode='auto') {
  if (!video.getAttribute('src') || video.error || video.networkState===3) {
    video.preload=mode;video.src=video.dataset.src;video.load();
  } else if (video.preload!==mode && mode==='auto') {
    video.preload='auto';
    if(video.readyState<2)video.load();
  }
}
function prime(record, mode='auto') { record.videos.forEach(video=>startLoading(video,mode)); }
function ready(video, signal, minimumState = 2) {
  if(signal?.aborted)return Promise.reject(new Error('cancelled'));
  if(video.readyState>=minimumState&&!video.error)return Promise.resolve();
  return new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>finish(new Error('timeout')),30000);
    const loaded=()=>{if(video.readyState>=minimumState&&!video.error)finish();},failed=()=>finish(new Error('media')),cancelled=()=>finish(new Error('cancelled'));
    const aborted=()=>{if(!video.getAttribute('src'))cancelled();};
    function finish(error){clearTimeout(timer);video.removeEventListener('loadeddata',loaded);video.removeEventListener('canplay',loaded);video.removeEventListener('seeked',loaded);video.removeEventListener('error',failed);video.removeEventListener('mediacancel',cancelled);video.removeEventListener('abort',aborted);signal?.removeEventListener('abort',cancelled);error?reject(error):resolve();}
    video.addEventListener('loadeddata',loaded,{once:true});video.addEventListener('error',failed,{once:true});
    video.addEventListener('canplay',loaded);video.addEventListener('seeked',loaded);
    video.addEventListener('mediacancel',cancelled,{once:true});video.addEventListener('abort',aborted);
    signal?.addEventListener('abort',cancelled,{once:true});
    startLoading(video);
  });
}
function siblingScene(scene=activeScene) {
  if(!scene)return;
  const group=scenes.filter(s=>s.modelKey===scene.modelKey&&s.precision===scene.precision);
  return group[(group.findIndex(s=>s.id===scene.id)+1)%group.length];
}
function scheduleWarm(scene=siblingScene(), intent=false) {
  clearTimeout(warmTimer);
  if(!scene || scene===activeScene || !comparisonNearby || mobileMedia.matches || constrainedNetwork() || document.hidden)return;
  const token=selection;
  warmTimer=setTimeout(()=>idle(()=>{
    if(document.hidden||mobileMedia.matches||constrainedNetwork()||!comparisonNearby||(!intent&&token!==selection))return;
    for(const record of pool.values())if(record!==activeRecord&&record.warming&&record.scene.id!==scene.id)releaseRecord(record);
    const record=getRecord(scene);record.warming=true;prime(record);
  }), intent?120:900);
}
function warmCurrent() {
  if(!activeRecord||constrainedNetwork()||(!comparisonVisible&&scrollY<40&&location.hash!=='#comparisons'))return;
  prime(activeRecord);
  const token=selection;
  Promise.all(activeRecord.videos.map(video=>ready(video))).then(()=>{if(token===selection)scheduleWarm();}).catch(()=>{});
}
function handleBuffering(video) {
  if(!desiredPlayback || buffering || (video!==baseline && video!==ours) || baseline.seeking || ours.seeking)return;
  // Ignore AbortError from a pending play() when playback is paused.
  pairIntent++;
  buffering=true;baseline.pause();ours.pause();setPairLoading(true,'Buffering both videos…');
}
function failPair(error, token) {
  if(token!==pairIntent)return;
  if(!pairMayPlay()){pausePair();return;}
  pairAutoplayBlocked=error?.name==='NotAllowedError';
  pairLoadFailed=!pairAutoplayBlocked;
  pausePair();$('#video-status').textContent='Playback could not start. Press play to try again.';
}
async function resumeBufferedPair(video) {
  if(!buffering||!desiredPlayback||(video!==baseline&&video!==ours)||baseline.readyState<3||ours.readyState<3)return;
  if(!pairMayPlay()){pausePair();return;}
  const token=pairIntent,record=activeRecord;buffering=false;ours.currentTime=baseline.currentTime;
  try {
    await Promise.all(record.videos.map(item=>item.play()));
    if(token!==pairIntent||record!==activeRecord||!desiredPlayback||!pairMayPlay()){stopInactiveRecord(record);return;}
    setPairLoading(false);setPlaying(pairButton,true,'both videos');startFrameClock();
  }catch(error){failPair(error,token);}
}
async function playPair(seek, automatic = false) {
  if(!activeRecord)return;
  if(document.hidden||!sufficientlyVisible($('#comparison-player'),automatic?.45:.01)||(automatic&&!automaticPlaybackAllowed()))return;
  if(scrubState)cancelScrub();
  if(!automatic){pairManuallyPaused=false;pairAutoplayBlocked=false;pairLoadFailed=false;}
  pairController?.abort();pairController=new AbortController();
  const token=++pairIntent,record=activeRecord,controller=pairController;
  pairAutomatic=automatic;pairCompleted=false;
  desiredPlayback=true;buffering=false;setPairLoading(true);
  try {
    await Promise.all(record.videos.map(video=>ready(video,controller.signal,3)));
    if(token!==pairIntent||record!==activeRecord||!desiredPlayback||!pairMayPlay()){stopInactiveRecord(record);return;}
    duration=Math.min(activeScene.duration,baseline.duration,ours.duration);
    if(Number.isFinite(seek))baseline.currentTime=ours.currentTime=Math.max(0,Math.min(seek,duration-.08));
    else if(baseline.currentTime>=duration-.1)baseline.currentTime=ours.currentTime=0;
    else ours.currentTime=baseline.currentTime;
    await Promise.all(record.videos.map(video=>video.play()));
    if(token!==pairIntent||record!==activeRecord||!desiredPlayback||!pairMayPlay()){stopInactiveRecord(record);return;}
    setPairLoading(false);setPlaying(pairButton,true,'both videos');startFrameClock();scheduleWarm();
  } catch(error) {failPair(error,token);}
}
function updateTime() {
  if(!duration||scrubState)return;
  const time=Math.min(baseline.currentTime,duration);
  $('#current-time').textContent=formatTime(time);$('#duration').textContent=formatTime(duration);
  $('#timeline').value=Math.round(1000*time/duration);
  $('#timeline').setAttribute('aria-valuetext',`${time.toFixed(1)} of ${duration.toFixed(1)} seconds`);
  if(desiredPlayback&&!baseline.seeking&&!ours.seeking&&ours.readyState>=2&&Math.abs(ours.currentTime-baseline.currentTime)>.12)ours.currentTime=baseline.currentTime;
  if(time>=duration-.025){pairCompleted=true;pausePair();}
}
function startFrameClock(){if(!frameHandle)frameHandle=requestAnimationFrame(frameClock);}
function frameClock() {
  frameHandle=0;if(!desiredPlayback)return;
  if(desiredPlayback&&performance.now()-lastTimeUpdate>50){updateTime();lastTimeUpdate=performance.now();}
  if(desiredPlayback)frameHandle=requestAnimationFrame(frameClock);
}
function fillSelect(select,options,value){
  select.replaceChildren(...options.map(option=>{const el=document.createElement('option');el.value=option;el.textContent=option;return el;}));
  select.value=options.includes(value)?value:options[0];
}
function updateSelectors(preferredPrecision=$('#demo-precision').value,preferredQuantizer=$('#demo-quantizer').value) {
  const options=scenes.filter(scene=>scene.modelKey===demoModel);
  fillSelect($('#demo-precision'),[...new Set(options.map(s=>s.precision))].sort(),preferredPrecision);
  const quantizers=[...new Set(options.filter(s=>s.precision===$('#demo-precision').value).map(s=>s.quantizer))].sort((a,b)=>quantizerOrder.indexOf(a)-quantizerOrder.indexOf(b));
  fillSelect($('#demo-quantizer'),quantizers,preferredQuantizer);
  $('#demo-precision').disabled=new Set(options.map(s=>s.precision)).size===1;
  selectScene(options.find(s=>s.precision===$('#demo-precision').value&&s.quantizer===$('#demo-quantizer').value));
}
function selectScene(scene) {
  if(!scene)return;
  cancelScrub();selection++;pausePair();pairCompleted=false;pairLoadFailed=false;pairAutoplayBlocked=false;clearTimeout(warmTimer);activeScene=scene;duration=scene.duration;
  const previous=activeRecord;activeRecord=getRecord(scene);activeRecord.warming=false;
  const [nextBaseline,nextOurs]=activeRecord.videos;
  if(nextBaseline!==baseline){baseline.removeAttribute('id');ours.removeAttribute('id');baseline.replaceWith(nextBaseline);ours.replaceWith(nextOurs);baseline=nextBaseline;ours=nextOurs;baseline.id='baseline-video';ours.id='ours-video';}
  if(baseline.readyState>=1)baseline.currentTime=ours.currentTime=0;
  $('#baseline-label').textContent=`${scene.quantizer} ${scene.precision}`;$('#ours-label').textContent=`${scene.quantizer} + TRACER`;
  $('#scene-meta').textContent=`${scene.model} · ${scene.precision} · ${scene.width} × ${scene.height} · ${scene.fps} fps · ${scene.case}`;
  $('#scene-caption').textContent=`${scene.title} · ${scene.sourceLabel||(scene.paperSection==='main'?'Main paper':'Paper appendix')}${scene.appendixFigure?' · Figure '+scene.appendixFigure:''}`;
  $('#duration').textContent=formatTime(duration);$('#current-time').textContent='0:00';$('#timeline').value=0;
  $('#video-status').textContent='Paired videos play together. Use the timeline to inspect the same moment.';
  $('#comparison-player').setAttribute('aria-labelledby',`model-${demoModel}`);
  for(const tab of document.querySelectorAll('#model-tabs .scene-tab')){const selected=tab.dataset.modelKey===demoModel;tab.setAttribute('aria-selected',String(selected));tab.tabIndex=selected?0:-1;}
  if(previous&&previous!==activeRecord){
    previous.touched=performance.now();
    if(!bufferedWindow(previous))releaseRecord(previous);
  }
  trimPool(scene.id);
  if(comparisonNearby)warmCurrent();
  comparisonVisible=sufficientlyVisible($('#comparison-player'));maybePlayPair();
}
function selectModel(key){demoModel=key;updateSelectors();}
pairButton.addEventListener('click',()=>desiredPlayback?pausePair(true):playPair());
$('#tail-button').addEventListener('click',()=>playPair(Math.max(0,duration-3)));
function cancelScrub() {
  seekSerial++;seekController?.abort();seekController=undefined;scrubState=undefined;
}
function beginScrub() {
  if(!activeRecord||!duration)return;
  if(!scrubState){
    scrubState={record:activeRecord,selection,resume:desiredPlayback,automatic:pairAutomatic,task:Promise.resolve(true),pointerId:null,keyboard:false,finishing:false,finishToken:0};
    pausePair();
  }
  scrubState.finishing=false;scrubState.finishToken++;
  return scrubState;
}
function seekFromTimeline() {
  const state=beginScrub();if(!state)return;
  state.finishing=false;seekController?.abort();seekController=new AbortController();
  const controller=seekController,token=++seekSerial,time=Number($('#timeline').value)/1000*duration;
  $('#current-time').textContent=formatTime(time);
  $('#timeline').setAttribute('aria-valuetext',`${time.toFixed(1)} of ${duration.toFixed(1)} seconds`);
  state.task=(async()=>{
    try{
      await Promise.all(state.record.videos.map(video=>ready(video,controller.signal)));
      if(token!==seekSerial||scrubState!==state||state.selection!==selection||state.record!==activeRecord)return false;
      state.record.videos.forEach(video=>{video.currentTime=Math.max(0,Math.min(time,duration-.02));});
      pairCompleted=false;return true;
    }catch{
      if(token===seekSerial&&!controller.signal.aborted)$('#video-status').textContent='Unable to seek. Please reload the video.';
      return false;
    }
  })();
}
async function finishScrub() {
  const state=scrubState;if(!state||state.finishing)return;
  state.pointerId=null;state.keyboard=false;state.finishing=true;
  const token=++state.finishToken,task=state.task,success=await task;
  if(scrubState!==state||token!==state.finishToken||!state.finishing||task!==state.task||state.selection!==selection)return;
  scrubState=undefined;seekController=undefined;updateTime();
  if(success&&state.resume)playPair(undefined,state.automatic);
}
const timeline=$('#timeline');
timeline.addEventListener('pointerdown',event=>{
  if(event.button!==0)return;
  const state=beginScrub();if(state)state.pointerId=event.pointerId;
});
timeline.addEventListener('input',seekFromTimeline);
timeline.addEventListener('change',()=>{if(scrubState?.pointerId===null&&!scrubState.keyboard)finishScrub();});
for(const type of ['pointerup','pointercancel'])window.addEventListener(type,event=>{
  if(scrubState?.pointerId===event.pointerId)finishScrub();
});
const seekKeys=new Set(['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','PageUp','PageDown','Home','End']);
timeline.addEventListener('keydown',event=>{if(seekKeys.has(event.key)){const state=beginScrub();if(state)state.keyboard=true;}});
timeline.addEventListener('keyup',event=>{if(seekKeys.has(event.key))finishScrub();});
timeline.addEventListener('blur',()=>{if(scrubState)finishScrub();});
$('#demo-precision').addEventListener('change',()=>updateSelectors());$('#demo-quantizer').addEventListener('change',()=>updateSelectors());
$('#demo-quantizer').addEventListener('focus',()=>scheduleWarm());
$('#fullscreen-button').addEventListener('click',async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await $('#comparison-player').requestFullscreen();}catch{$('#video-status').textContent='Fullscreen is unavailable in this browser.';}});
function stopHero(manual=false){
  if(manual)heroManuallyPaused=true;
  heroIntent++;heroController?.abort();heroController=undefined;heroRequested=false;hero.pause();setPlaying(heroButton,false,'preview');
}
const heroOnScreen=()=>sufficientlyVisible(hero,heroAutomatic?.45:.01);
const heroMayPlay=()=>!document.hidden&&heroOnScreen()&&(!heroAutomatic||automaticPlaybackAllowed());
async function playHero(automatic=false){
  if(!hero.dataset.src||document.hidden||!sufficientlyVisible(hero,automatic?.45:.01)||(automatic&&!automaticPlaybackAllowed()))return;
  if(!automatic){heroManuallyPaused=false;heroAutoplayBlocked=false;heroLoadFailed=false;}
  heroController?.abort();heroController=new AbortController();
  const token=++heroIntent,controller=heroController;heroAutomatic=automatic;heroRequested=true;
  try{
    await ready(hero,controller.signal,3);
    if(token!==heroIntent)return;
    if(!heroMayPlay()){stopHero();return;}
    await hero.play();
    if(token===heroIntent&&!heroMayPlay())stopHero();
    else if(token!==heroIntent&&!heroRequested)hero.pause();
  }catch(error){if(token===heroIntent){
    if(heroMayPlay()){heroAutoplayBlocked=error?.name==='NotAllowedError';heroLoadFailed=!heroAutoplayBlocked;}
    stopHero();
  }}
}
function maybePlayHero(){
  if(!heroRequested&&!heroManuallyPaused&&!heroAutoplayBlocked&&!heroLoadFailed&&automaticPlaybackAllowed()&&!document.hidden&&sufficientlyVisible(hero))playHero(true);
}
heroButton.addEventListener('click',()=>heroRequested||!hero.paused?stopHero(true):playHero());
hero.addEventListener('play',()=>{if(!heroRequested||!heroMayPlay())hero.pause();else setPlaying(heroButton,true,'preview');});
hero.addEventListener('pause',()=>setPlaying(heroButton,false,'preview'));
const nearbyObserver=new IntersectionObserver(entries=>{
  comparisonNearby=entries[0].isIntersecting;
  if(comparisonNearby)warmCurrent();
  else{clearTimeout(warmTimer);for(const record of pool.values())if(record!==activeRecord&&record.warming)releaseRecord(record);}
},{rootMargin:'280px 0px',threshold:0});nearbyObserver.observe($('#comparisons'));
function updatePlaybackVisibility(){
  const wasHeroVisible=heroVisible;heroVisible=sufficientlyVisible(hero);
  const wasVisible=comparisonVisible;comparisonVisible=sufficientlyVisible($('#comparison-player'));
  if(heroRequested&&!heroMayPlay())stopHero();
  if(desiredPlayback&&!pairMayPlay())pausePair();
  if(heroVisible&&!wasHeroVisible)heroLoadFailed=false;
  if(comparisonVisible&&!wasVisible){pairCompleted=false;pairLoadFailed=false;warmCurrent();}
  maybePlayHero();maybePlayPair();
}
function scheduleVisibilityUpdate(){
  if(!visibilityFrame)visibilityFrame=requestAnimationFrame(()=>{visibilityFrame=0;updatePlaybackVisibility();});
}
const visibilityObserver=new IntersectionObserver(scheduleVisibilityUpdate,{threshold:Array.from({length:21},(_,i)=>i/20)});
visibilityObserver.observe(hero);visibilityObserver.observe($('#comparison-player'));
window.addEventListener('scroll',scheduleVisibilityUpdate,{passive:true});
window.addEventListener('resize',scheduleVisibilityUpdate,{passive:true});
window.visualViewport?.addEventListener('scroll',scheduleVisibilityUpdate,{passive:true});
window.visualViewport?.addEventListener('resize',scheduleVisibilityUpdate,{passive:true});
document.addEventListener('fullscreenchange',scheduleVisibilityUpdate);
document.addEventListener('visibilitychange',()=>{
  if(document.hidden){cancelScrub();stopHero();pausePair();clearTimeout(warmTimer);}
  else{if(comparisonNearby)warmCurrent();scheduleVisibilityUpdate();}
});
reducedMotion.addEventListener('change',()=>{
  if(reducedMotion.matches){if(heroAutomatic)stopHero();if(pairAutomatic)pausePair();}
  scheduleVisibilityUpdate();
});
mobileMedia.addEventListener('change',()=>{
  if(mobileMedia.matches){
    clearTimeout(warmTimer);clearTimeout(intentTimer);
    for(const record of pool.values())if(record!==activeRecord&&record.warming)releaseRecord(record);
    trimPool(activeRecord?.scene.id);
  }else if(comparisonNearby)warmCurrent();
  scheduleVisibilityUpdate();
});
connection?.addEventListener('change',()=>{
  if(constrainedNetwork()){
    if(connection?.saveData){if(heroAutomatic)stopHero();if(pairAutomatic)pausePair();}
    clearTimeout(warmTimer);for(const record of pool.values())if(record!==activeRecord)releaseRecord(record);
  }else if(comparisonNearby)warmCurrent();
  scheduleVisibilityUpdate();
});
function renderResults() {
  if(!results)return;
  const modelName=model==='hyworld'?'HY-World 1.5':'LingBot-World 2.0 1.3B';
  const precision=$('#precision').value,key=$('#metric').value==='image'?'imaging_quality':'imaging_quality_last3s';
  const rows=results.primary_rows.filter(row=>row.model===modelName),reference=rows.find(row=>row.precision==='BF16').metrics[key];
  const body=$('#result-rows');body.replaceChildren();let total=0;
  results.quantizers.forEach(quantizer=>{
    const pair=rows.filter(row=>row.precision===precision&&row.quantizer===quantizer);
    const a=pair.find(row=>!row.tracer).metrics[key],b=pair.find(row=>row.tracer).metrics[key],gain=b-a;total+=gain;
    const tr=document.createElement('tr');
    [quantizer,a.toFixed(2),b.toFixed(2),`${gain>=0?'+':''}${gain.toFixed(2)}`].forEach(text=>{const td=document.createElement('td');td.textContent=text;tr.append(td);});
    const td=document.createElement('td'),bars=document.createElement('div');bars.className='mini-bars';bars.setAttribute('aria-hidden','true');
    [a,b].forEach(value=>{const bar=document.createElement('span');bar.style.width=`${value}%`;bars.append(bar);});td.append(bars);tr.append(td);body.append(tr);
  });
  $('#result-gain').textContent=`+${(total/4).toFixed(2)}`;$('#bf16-reference').textContent=`BF16 reference: ${reference.toFixed(2)}`;
  const setting=results.primary_models.find(row=>row.name===modelName);
  $('#result-footnote').textContent=`Dataset-mean ${key==='imaging_quality'?'imaging quality':'imaging quality over the final 3 seconds'}. Higher is better. ${modelName} · approximately ${setting.approx_duration_seconds} s · ${setting.resolution.join(' × ')} · full-history KV caching. SVDQuant refits its native low-rank branch.`;
}
for(const button of document.querySelectorAll('[data-model]'))button.addEventListener('click',()=>{model=button.dataset.model;for(const b of document.querySelectorAll('[data-model]')){b.classList.toggle('active',b===button);b.setAttribute('aria-pressed',b===button);}renderResults();});
$('#precision').addEventListener('change',renderResults);$('#metric').addEventListener('change',renderResults);
function init(){
  try{
    scenes = window.TRACER_DEMOS;
    results = window.TRACER_RESULTS;
    const heroScene = window.TRACER_HERO;
    const models=[...new Set(scenes.map(s=>s.modelKey))];
    models.forEach((key,index)=>{
      const button=document.createElement('button');button.type='button';button.className='scene-tab';button.id=`model-${key}`;button.dataset.modelKey=key;button.setAttribute('role','tab');button.setAttribute('aria-controls','comparison-player');button.setAttribute('aria-label',scenes.find(s=>s.modelKey===key).model);button.textContent=modelLabels[key];
      button.addEventListener('click',()=>selectModel(key));
      const intent=()=>{clearTimeout(intentTimer);intentTimer=setTimeout(()=>{const scene=scenes.find(s=>s.modelKey===key&&s.precision===$('#demo-precision').value&&s.quantizer===$('#demo-quantizer').value)||scenes.find(s=>s.modelKey===key);scheduleWarm(scene,true);},100);};
      button.addEventListener('pointerenter',intent);button.addEventListener('focus',intent);button.addEventListener('pointerleave',()=>clearTimeout(intentTimer));
      button.addEventListener('keydown',event=>{let next;if(event.key==='ArrowRight')next=(index+1)%models.length;if(event.key==='ArrowLeft')next=(index+models.length-1)%models.length;if(event.key==='Home')next=0;if(event.key==='End')next=models.length-1;if(next!==undefined){event.preventDefault();selectModel(models[next]);$('#model-'+models[next]).focus();}});$('#model-tabs').append(button);
    });
    demoModel=models[0];updateSelectors('W4A8','GPTQ');renderResults();
    hero.dataset.src=heroScene.tracer.video;hero.poster=heroScene.tracer.poster;
    $('#hero-scene-label').textContent=heroScene.caption;
    $('#hero-footnote').textContent=heroScene.description;
    updatePlaybackVisibility();
  }catch{$('#video-status').textContent='The comparisons could not be loaded. Please refresh to try again.';}
}
init();
