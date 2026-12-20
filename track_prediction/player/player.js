const data = JSON.parse($('payload').textContent);
$('payload').remove();
document.title = $('title').textContent = data.title;
$('foot').textContent = data.note || '偏差以同一轨迹的后续观测为参照。';
$('scaleFlag').hidden = !data.note;

let clip, frames, index, horizon, playing = false, loop = true;
let clockStart, anchor, request, wanted = 0, dragging = false;
const cache = new Map();
const elapsed = i => frames[i].t - frames[0].t;
const last = () => frames.length - 1;
const duration = () => elapsed(last());
function paintFrame(img, f, error) {
  const c = $('picture').getContext('2d');
  const {width:w,height:h,roadWidth:rw,offset:[cx,cy],scale:s} = clip;
  const map = ([x,y]) => [w+cx+s*x,cy-s*y];
  c.drawImage(img,0,0);
  c.save();
  c.beginPath(); c.rect(0,0,w,h); c.clip();
  if (f.hull) line(c,[...f.hull,f.hull[0]],'#ffcf69bd',1.6,[7,5]);
  dot(c,f.uv,12,'#0c2a3b70',palette.track,2);
  dot(c,f.uv,4,palette.track,palette.dark,1);
  c.restore();
  c.save();
  c.beginPath(); c.rect(w,0,rw,h); c.clip();
  c.fillStyle=palette.dark; c.fillRect(w,0,3,h);
  if (f.xy) {
    const path=[];
    for (let j=index; j>=0 && frames[j].segment===f.segment; j--) path.push(map(frames[j].xy));
    line(c,path,'#103845b8',7);
    line(c,path,palette.track,3.5);
    if (error) {
      const a=map(frames[error.start].xy), p=map(error.predicted), q=map(error.observed);
      dot(c,a,4,'white',palette.dark);
      connector(c,p,q,5);
    } else dot(c,map(f.xy),6,palette.obs);
  }
  const bar=10**Math.floor(Math.log10(rw*.38/s));
  c.font='bold 14px Segoe UI,sans-serif';
  c.fillStyle='#0d2437be'; c.fillRect(w+12,h-38,bar*s+62,28);
  c.fillStyle='#fff'; c.fillText(bar+' m',w+30+bar*s,h-19);
  line(c,[[w+20,h-27],[w+20,h-21],[w+20+s*bar,h-21],[w+20+s*bar,h-27]],'white',2);
  c.restore();
}

function drawError(f, e) {
  const {c,w,h}=surface('zoom');
  $('notice').hidden=!!e;
  $('grid').hidden=!e;
  $('distance').textContent=e ? e.distance.toFixed(3)+' m' : '—';
  if (!e) {
    const first=frames.findIndex(r=>r.errors[horizon]);
    $('jump').hidden=first<0;
    $('reason').textContent=first<0 ? '片段内没有可验证的预测' :
      f.lost ? '当前帧稳像失败' : !f.xy ? '车辆在标定范围外' :
      index<first ? '等待首个预测到达目标时刻' : '当前帧没有对应的预测';
    $('timing').textContent=first<0 ? '可尝试更短的预测时长' : '首次对照在 '+seconds(frames[first].t);
    return;
  }
  const dx=e.predicted[0]-e.observed[0], dy=e.predicted[1]-e.observed[1];
  const unit=Math.max(.0001,e.distance/2.5);
  const base=10**Math.floor(Math.log10(unit));
  const grid=[1,2,5,10].find(n=>n*base>=unit)*base;
  const gap=Math.max(4,Math.min(38,(w-40)/3,(h-53)/2.6));
  const k=gap/grid;
  const mid=[w/2,h/2-5];
  const p=[mid[0]+dx*k/2,mid[1]-dy*k/2], q=[mid[0]-dx*k/2,mid[1]+dy*k/2];
  for(let x=mid[0]%gap; x<w; x+=gap) line(c,[[x,0],[x,h]],'#dae5e9',1);
  for(let y=mid[1]%gap; y<h; y+=gap) line(c,[[0,y],[w,y]],'#dae5e9',1);
  connector(c,p,q,5.5);
  $('grid').textContent='放大图 · 每格 '+Number(grid.toPrecision(3))+' m';
  const interpolated=Math.abs(e.target-f.t)>1e-8;
  $('timing').textContent=seconds(frames[e.start].t)+'  →  '+seconds(e.target)+(interpolated?' · 插值':'');
}

const left=47, right=24;
function chart() {
  const {c,w,h}=surface('chart');
  const span=w-left-right, bottom=h-24;
  const vals=frames.filter(f=>f.speed!=null).map(f=>f.speed);
  const lo=Math.max(0,Math.floor(Math.min(...vals,Infinity)*10)/10);
  const hi=Math.max(...vals,0);
  const range=hi-lo;
  const step=range < .2 ? .05 : range < 2 ? .5 : 1;
  const min=vals.length ? Math.max(0,Math.floor(lo/step)*step-step) : 0;
  const max=vals.length ? Math.ceil(hi/step)*step+step : 1;
  const x=i=>left+elapsed(i)/(duration()||1)*span;
  const y=v=>bottom-(v-min)/(max-min)*(bottom-10);
  c.font='12px Segoe UI, sans-serif'; c.fillStyle='#526778';
  c.textAlign='right';
  for(let j=0;j<4;j++){
    const v=min+(max-min)*j/3;
    line(c,[[left,y(v)],[w-right,y(v)]],'#dde6e9',1);
    c.fillText(v.toFixed(max<=1?2:1),left-9,y(v)+4);
  }
  c.textAlign='center';
  const ticks=w<500?3:6;
  for(let j=0;j<=ticks;j++){
    c.fillText((duration()*j/ticks).toFixed(2)+'s',left+span*j/ticks,h-4);
  }
  const fill=c.createLinearGradient(0,8,0,bottom);
  fill.addColorStop(0,'#18b29242');fill.addColorStop(1,'#18b29204');
  let run=[];
  function flush() {
    if(run.length>1) {
      line(c,run,'#00806e',2.5);
      c.lineTo(run[run.length-1][0],bottom); c.lineTo(run[0][0],bottom);
      c.closePath(); c.fillStyle=fill; c.fill();
    } else if(run.length) dot(c,run[0],3,palette.obs);
    run=[];
  }
  frames.forEach((f,i)=>{
    if(f.speed==null || (i && frames[i-1].segment!==f.segment)) flush();
    if(f.speed!=null) run.push([x(i),y(f.speed)]);
  });
  flush();
  const f=frames[index], e=f.errors[horizon];
  if(e) {
    line(c,[[x(e.start),4],[x(e.start),bottom]],'#c07c14',1.6,[4,4]);
    dot(c,[x(e.start),y(frames[e.start].speed)],4.5,palette.pred);
  }
  line(c,[[x(index),4],[x(index),bottom]],palette.dark,1.7);
  if(f.speed!=null) dot(c,[x(index),y(f.speed)],5.5,palette.obs);
}

function imageAt(i) {
  if (i<0 || i>last()) return;
  if (!cache.has(i)) {
    const img=new Image();
    img.src='data:image/jpeg;base64,'+frames[i].jpg;
    cache.set(i,img);
  }
  return cache.get(i);
}

function render() {
  const ticket=++wanted;
  const img=imageAt(index);
  const display=()=>{
    if(ticket!==wanted) return;
    const f=frames[index],e=f.errors[horizon];
    paintFrame(img,f,e);
    chart();drawError(f,e);
    $('pts').textContent=seconds(f.t);
    $('frame').textContent='第 '+(index+1)+' / '+frames.length+' 帧';
    $('time').textContent=elapsed(index).toFixed(3)+' / '+seconds(duration());
    $('scrub').value=index;
    $('scrub').setAttribute('aria-valuetext',$('frame').textContent);
    $('prev').disabled=$('home').disabled=index===0;
    $('next').disabled=$('end').disabled=index===last();
    $('status').hidden=!!f.xy;
    $('status').textContent=f.lost?'稳像失败':'超出标定范围';
    $('speed').textContent=f.speed==null?'—':fmt(f.speed);
  };
  if(img.complete && img.naturalWidth) display();
  else img.onload=display;
  for(const k of cache.keys()) if(Math.abs(k-index)>6) cache.delete(k);
  for(let j=-1;j<=4;j++) imageAt(index+j);
}

function stop(){
  playing=false;
  cancelAnimationFrame(request);
  $('playIcon').setAttribute('d','M6 3v18l15-9Z');
  $('play').setAttribute('aria-label','播放');
}

function seek(i){
  stop();index=clamp(i,0,last());render();
}

function tick(now){
  if(!playing) return;
  const time=elapsed(anchor)+(now-clockStart)*Number($('rate').value)/1000;
  const end=duration()+elapsed(last())-elapsed(Math.max(0,last()-1));
  if (time>=end) {
    if(!loop) return seek(last());
    index=anchor=0; clockStart=now;render();
  } else {
    let i=index;
    while(i<last() && elapsed(i+1)<=time+1e-8) i++;
    if(i!==index){index=i;render()}
  }
  request=requestAnimationFrame(tick);
}

function toggle(){
  if(playing) return stop();
  if(last()===0) return;
  if(index===last()) seek(0);
  playing=true; anchor=index; clockStart=performance.now();
  $('playIcon').setAttribute('d','M5 3h5v18H5zM14 3h5v18h-5z');
  $('play').setAttribute('aria-label','暂停');
  request=requestAnimationFrame(tick);
}

function choose(i){
  stop();cache.clear();
  clip=data.clips[i];frames=clip.frames;
  $('picture').width=clip.width+clip.roadWidth;
  $('picture').height=clip.height;
  $('scrub').max=last();
  const speeds=frames.filter(f=>f.speed!=null).map(f=>f.speed);
  $('mean').textContent=speeds.length?'平均 '+fmt(speeds.reduce((a,b)=>a+b)/speeds.length)+' km/h':'观测时间不足';
  $('subtitle').textContent=seconds(frames[0].t)+' – '+seconds(frames[last()].t)+'　·　'+frames.length+' 帧';
  for(const f of frames){
    f.errors=Object.fromEntries(Object.entries(f.errors).map(([s,v])=>[Number(s),v]));
  }
  horizon=clip.horizons[0];
  buttons($('horizons'),clip.horizons.map(x=>x+' s'),0,j=>{
    horizon=clip.horizons[j];render();
  });
  // Open on a verified prediction, not a blank warm-up frame.
  const valid=frames.map((f,k)=>f.errors[horizon]?k:-1).filter(k=>k>=0);
  seek(valid.length?valid[Math.floor(valid.length*.36)]:0);
}

function scrub(e) {
  const box=$('chart').getBoundingClientRect();
  const t=duration()*clamp((e.clientX-box.left-left)/(box.width-left-right),0,1);
  let low=0,high=last();
  while(low<high){
    const mid=(low+high)>>1;
    if(elapsed(mid)<t) low=mid+1; else high=mid;
  }
  seek(low && t-elapsed(low-1)<elapsed(low)-t ? low-1:low);
}

$('chart').onpointerdown=e=>{
  dragging=true;$('chart').setPointerCapture(e.pointerId);scrub(e);
};
$('chart').onpointermove=e=>{if(dragging) scrub(e)};
$('chart').onlostpointercapture=()=>{dragging=false};
$('scrub').oninput=e=>seek(Number(e.target.value));
$('view').onclick=$('play').onclick=toggle;
$('prev').onclick=()=>seek(index-1);
$('next').onclick=()=>seek(index+1);
$('home').onclick=()=>seek(0);
$('end').onclick=()=>seek(last());
$('jump').onclick=()=>seek(frames.findIndex(f=>f.errors[horizon]));
$('loop').onclick=()=>{loop=!loop;$('loop').setAttribute('aria-pressed',loop)};
$('rate').onchange=()=>{if(playing){anchor=index;clockStart=performance.now()}};
window.addEventListener('keydown',e=>{
  if(e.altKey||e.ctrlKey||e.metaKey||e.target.tagName==='SELECT')return;
  const go={ArrowLeft:()=>seek(index-1),ArrowRight:()=>seek(index+1),
            Home:()=>seek(0),End:()=>seek(last()),Space:()=>{if(!e.repeat)toggle()}};
  if(Object.hasOwn(go,e.code)){e.preventDefault();go[e.code]()}
});
window.addEventListener('resize',()=>{chart();drawError(frames[index],frames[index].errors[horizon])});
$('rate').addEventListener('change',()=>{$('play').focus({preventScroll:true})});
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
buttons($('clips'),data.clips.map(c=>c.label),0,choose);
choose(0);
