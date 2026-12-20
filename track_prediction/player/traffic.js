const data=JSON.parse($('payload').textContent);
$('payload').remove();
const {ticks,rows,horizons}=data, last=ticks.length-1;
const movie=document.createElement('video');
movie.playsInline=true;
movie.muted=true;
movie.preload='auto';
$('view').prepend(movie);
const canvas=$('picture');
canvas.width=data.width+data.panel;
canvas.height=data.height;
const idList=new Map(), series=new Map();
let peak=0, peakCount=-1, index=0, pin='', selected='', horizon=horizons[0], focus=false;
for(let i=0;i<ticks.length;i++){
  let count=0;
  for(const [k,b] of Object.entries(rows[i])){
    if(!idList.has(k)) idList.set(k,i);
    if(b.errors) b.errors=Object.fromEntries(Object.entries(b.errors).map(([s,v])=>[Number(s),v]));
    if(b.speed==null) continue;
    count++;
    if(!series.has(k)) series.set(k,[]);
    series.get(k).push(i);
  }
  if(count>peakCount){peak=i;peakCount=count}
}
const labels={lk:'LK 光流',cotracker3:'CoTracker3','cotracker3-long':'CoTracker3 长时追踪',tapnext:data.reseed?'TAPNext 重选点':'TAPNext'};
document.title=$('title').textContent='全程多车回放 · '+(labels[data.tracker]||'LK 光流');
$('subtitle').textContent=ticks.length+' 帧  ·  '+idList.size+' 段轨迹  ·  '+series.size+' 段有速度估计';
$('foot').textContent=(data.note||'速度以路面标定为准。')+
  (rows.some(row=>Object.values(row).some(b=>b.zone==='extended'))?' 橙色区域按同一路面外推，精度待核。':'');
document.querySelector('.legend').innerHTML=
  (data.mainCanvas?'<span><i class="hist"></i>左侧道路</span><span><i class="hist extra"></i>右侧主路</span>':
    '<span><i class="hist"></i>标定区</span><span><i class="hist extra"></i>外推区</span>')+
  '<span><i class="hist outside"></i>仅追踪</span><span><i class="forecast"></i>未来 '+horizon+' s</span>'+
  '<span>点击车辆选中 · 框内速度为 km/h</span>';
$('clips').innerHTML='<button id="auto">自动跟随</button><button id="peak">多车同框</button>'+
  '<select id="car" aria-label="选择轨迹"><option value="">选择轨迹</option></select>';
const car=$('car');
if(data.joins?.length){
  const nextJoin=document.createElement('button');
  nextJoin.textContent='查看重连';
  nextJoin.title='从短时失联前半秒开始播放，再点一次跳到下一处';
  let j=0;
  nextJoin.onclick=()=>{
    const record=data.joins[j];
    select(record.k);
    seek(nearest(Math.max(0,record.start-.5)));
    nextJoin.textContent='重连 '+(j+1)+' / '+data.joins.length;
    j=(j+1)%data.joins.length;
    toggle();
  };
  $('clips').append(nextJoin);
}
for(const k of [...series.keys(), ...[...idList.keys()].filter(k=>!series.has(k))]){
  const i=series.get(k)?.[0]??idList.get(k);
  car.add(new Option('#'+k+'  ·  '+ticks[i].toFixed(1)+' s'+(series.has(k)?'':'  仅追踪'),k));
}
const current=document.querySelector('aside .caption');
current.id='current';
$('timing').insertAdjacentHTML('afterend',
  '<div id="key"><b>◆ 此前预测</b><b>● 后续观测</b><b>━ 偏差</b></div>');
document.querySelector('.chartTitle h2').insertAdjacentHTML('beforeend',
  '<button id="focus" title="放大所选车辆的速度曲线">聚焦此车</button>');
$('scrub').id='meter';
const meter=$('meter');
document.querySelector('.chart').after(meter);
meter.max=last;
$('rate').value='1';
function best(row){
  let winner='', high=-1;
  for(const [k,b] of Object.entries(row)){
    if(!b.zone) continue;
    const score=(b.speed!=null?1:0)+(b.speed>4?4:0)+(b.zone==='calibrated'?1:0)+
      (b.errors[horizon]?1:0);
    if(score>high){winner=k;high=score}
  }
  return winner;
}
function point([x,y],zone){
  const m=zone==='main'?data.mainCanvas:data.canvas;
  return [data.width+m[0][0]*x+m[0][2],m[1][1]*y+m[1][2]];
}
function nearest(t){
  let a=0,b=last;
  while(a<b){
    const mid=(a+b)>>1;
    if(ticks[mid]<t)a=mid+1;else b=mid;
  }
  return a>0&&t-ticks[a-1]<ticks[a]-t ? a-1:a;
}

function comparison(b,e){
  const {c,w,h}=surface('zoom');
  $('distance').textContent=e?e.distance.toFixed(3)+' m':'—';
  $('notice').hidden=!!e;
  $('grid').hidden=!e;
  if(!e){
    const first=(series.get(selected)||[]).find(i=>rows[i][selected].errors[horizon]);
    $('jump').hidden=first==null;
    $('jump').onclick=()=>seek(first);
    const gap=data.joins?.find(r=>r.k===selected&&ticks[index]>r.start&&ticks[index]<r.end);
    $('reason').textContent=gap?'短时失联 · 沿用 #'+selected+' 编号':
      !data.valid[index]?'本帧未通过稳像检查':
      !selected?'当前没有可测速的车辆':!b?'这辆车当前不可见':
      !b.zone?'当前只追踪位置':first==null?'此车缺少该时长的对照':
      index<first?'预测尚未到达目标时刻':'本帧没有可对照的预测';
    $('timing').textContent=gap?'重新检出于 '+seconds(gap.end):first!=null?'首次对照在 '+seconds(ticks[first]):'选择车辆或点击“多车同框”';
    return;
  }
  const dx=e.predicted[0]-e.observed[0],dy=e.predicted[1]-e.observed[1];
  const grid=10**Math.floor(Math.log10(Math.max(1e-4,e.distance/2)));
  const step=[1,2,5,10].find(n=>n*grid>=e.distance/2.5)*grid;
  const gap=Math.max(3,Math.min(40,(w-32)/3,(h-40)/2.7));
  const x=w/2,y=h/2-6,k=gap/step/2;
  for(let a=x%gap;a<w;a+=gap)line(c,[[a,0],[a,h]],'#dae5e9',1);
  for(let a=y%gap;a<h;a+=gap)line(c,[[0,a],[w,a]],'#dae5e9',1);
  connector(c,[x+dx*k,y-dy*k],[x-dx*k,y+dy*k],5);
  $('grid').textContent='每格 '+Number(step.toPrecision(3))+' m';
  $('timing').textContent=seconds(ticks[e.start])+' → '+seconds(e.target)+
    (Math.abs(ticks[index]-e.target)>1e-8?' · 插值':'');
}

function range(){
  const list=series.get(selected);
  if(focus&&list?.length) return [Math.max(0,ticks[list[0]]-.15),Math.min(ticks[last],ticks[list.at(-1)]+.15)];
  return [0,ticks[last]];
}
function chart(error){
  const {c,w,h}=surface('chart');
  const [start,end]=range(), bottom=h-25;
  const x=i=>44+(w-72)*(ticks[i]-start)/(end-start||1);
  const entries=focus&&series.has(selected)?[[selected,series.get(selected)]]:[...series];
  const values=entries.flatMap(([k,list])=>list.map(i=>rows[i][k].speed));
  const lo=focus&&values.length?Math.max(0,Math.floor(Math.min(...values))-1):0;
  const hi=Math.max(lo+1,Math.ceil(Math.max(0,...values)/(focus?1:10))*(focus?1:10)+(focus?1:0));
  const y=v=>bottom-(v-lo)*(bottom-11)/(hi-lo);
  c.font='12px Segoe UI, sans-serif';c.fillStyle='#516773';c.textAlign='right';
  for(let j=0;j<4;j++){
    const v=lo+(hi-lo)*j/3;
    line(c,[[44,y(v)],[w-28,y(v)]],'#dce6e9',1);
    c.fillText(v.toFixed(hi-lo<8?1:0),36,y(v)+4);
  }
  c.textAlign='center';
  const marks=w<490?3:6;
  for(let j=0;j<=marks;j++) c.fillText((start+(end-start)*j/marks).toFixed(focus?2:1)+'s',
    44+(w-72)*j/marks,h-4);
  entries.sort(([a],[b])=>Number(a===selected)-Number(b===selected));
  for(const [k,list] of entries){
    const color=k===selected?'#006a60':['extended','main'].includes(rows[list[0]][k].zone)?'#dda34c':'#6abfa9';
    const run=[];
    const flush=()=>{
      if(run.length===1) dot(c,run[0],2.5,color,color);
      else line(c,run,color,k===selected?3:1.8);
      run.length=0;
    };
    let prev=-1;
    for(const i of list){
      const b=rows[i][k];
      if(i!==prev+1||rows[prev]?.[k]?.segment!==b.segment) flush();
      run.push([x(i),y(b.speed)]);prev=i;
    }
    flush();
  }
  if(error) line(c,[[x(error.start),4],[x(error.start),bottom]],'#bd7214',1.8,[4,4]);
  if(ticks[index]>=start&&ticks[index]<=end){
    line(c,[[x(index),4],[x(index),bottom]],palette.dark,1.7);
    const v=rows[index][selected]?.speed;
    if(v!=null)dot(c,[x(index),y(v)],5,palette.obs);
  }
}

function display(i){
  index=clamp(i,0,last);
  const row=rows[index];
  selected=pin||best(row);
  const b=row[selected], e=b?.errors?.[horizon];
  const c=canvas.getContext('2d');
  c.clearRect(0,0,canvas.width,canvas.height);
  if(b){
    const [l,t,r,d]=b.box;
    c.strokeStyle='#ffffff';c.lineWidth=3;
    c.strokeRect(l-3,t-3,r-l+6,d-t+6);
    if(e) connector(c,point(e.predicted,b.zone),point(e.observed,b.zone),6);
  }
  $('status').hidden=data.valid[index];
  $('status').textContent='稳像未通过 · 仅追踪';
  $('auto').setAttribute('aria-pressed',!pin);
  current.textContent=selected?'#'+selected+'  ·  当前车速':'当前车速';
  const zone=b?.zone||'';
  $('scaleFlag').dataset.zone=zone;
  $('scaleFlag').textContent=zone==='main'?'右侧主路':zone==='extended'?'外推估计':
    zone?(data.mainCanvas?'左侧道路':'标定区'):!selected?'仅追踪':b?'仅追踪':'未见此车';
  $('speed').textContent=b?.speed!=null?fmt(b.speed):'—';
  $('frame').textContent='第 '+(index+1)+' / '+ticks.length+' 帧';
  $('time').textContent=ticks[index].toFixed(3)+' / '+seconds(ticks[last]);
  meter.value=index;
  meter.setAttribute('aria-valuetext',$('frame').textContent);
  $('prev').disabled=$('home').disabled=index===0;
  $('next').disabled=$('end').disabled=index===last;
  $('focus').disabled=!series.has(selected);
  $('focus').setAttribute('aria-pressed',focus);
  $('focus').textContent=focus?'全程曲线':'聚焦此车';
  const list=series.get(selected);
  $('mean').textContent=list?'#'+selected+'  ·  平均 '+fmt(list.reduce((a,j)=>a+rows[j][selected].speed,0)/list.length)+' km/h':'点击车框查看单车曲线';
  comparison(b,e);
  chart(e);
}

function pause(){
  movie.pause();
  $('playIcon').setAttribute('d','M6 3v18l15-9Z');
  $('play').setAttribute('aria-label','播放');
}
function seek(i){
  pause();
  i=clamp(i,0,last);
  // Seek just inside the desired frame instead of on an ambiguous PTS boundary.
  movie.currentTime=ticks[i]+(i===last?0:(ticks[i+1]-ticks[i])/4);
  display(i);
}
function toggle(){
  if(!movie.paused){pause();return}
  if(index===last)seek(0);
  movie.play().catch(err=>{
    if(err.name==='AbortError')return;
    $('status').textContent='无法播放，请用本地浏览器打开或查看同目录的 MP4';
    $('status').hidden=false;
  });
}
movie.onplay=()=>{
  $('playIcon').setAttribute('d','M5 3h5v18H5zM14 3h5v18h-5z');
  $('play').setAttribute('aria-label','暂停');
};
movie.onended=()=>{pause();display(last)};
movie.onpause=()=>{if(movie.paused)pause()};
movie.onerror=()=>{
  $('status').hidden=false;
  $('status').textContent='浏览器无法解码视频，请查看同目录的 MP4';
};
movie.onloadeddata=()=>display(index);
movie.loop=true;
if(movie.requestVideoFrameCallback){
  function sync(now, meta){
    if(!movie.paused&&!movie.seeking)display(nearest(meta.mediaTime));
    movie.requestVideoFrameCallback(sync);
  }
  movie.requestVideoFrameCallback(sync);
}else{
  movie.ontimeupdate=()=>{if(!movie.paused)display(nearest(movie.currentTime))};
}
function select(k){
  pin=k;focus=false;car.value=k;display(index);
}
$('auto').onclick=()=>select('');
$('peak').onclick=()=>{select('');seek(peak)};
$('peak').title='跳到同时有最多车速读数的画面';
car.onchange=()=>{
  const k=car.value;
  select(k);
  if(k){
    const list=series.get(k);
    focus=!!list;
    seek(list?.find(i=>rows[i][k].errors[horizon])??list?.[0]??idList.get(k));
  }
  $('play').focus({preventScroll:true});
};
$('focus').onclick=()=>{
  focus=!focus;
  if(focus){pin=selected;car.value=selected}
  display(index);
};
buttons($('horizons'),horizons.map(h=>h+' s'),0,j=>{horizon=horizons[j];display(index)});
$('view').onclick=e=>{
  const rect=canvas.getBoundingClientRect();
  const x=(e.clientX-rect.left)*canvas.width/rect.width;
  const y=(e.clientY-rect.top)*canvas.height/rect.height;
  const hits=[];
  for(const [k,b] of Object.entries(rows[index])){
    const [l,t,r,d]=b.box;
    if(x>=l&&x<=r&&y>=t-22&&y<=d)hits.push([(r-l)*(d-t),k]);
    if(b.xy){
      const [u,v]=point(b.xy,b.zone);
      if(Math.hypot(x-u,y-v)<20)hits.push([0,k]);
    }
  }
  if(!hits.length){toggle();return}
  pause();select(hits.sort((a,b)=>a[0]-b[0])[0][1]);
};
let dragRange;
function scrub(e){
  const r=$('chart').getBoundingClientRect();
  const x=clamp((e.clientX-r.left-44)/(r.width-72),0,1);
  seek(nearest(dragRange[0]+x*(dragRange[1]-dragRange[0])));
}
$('chart').onpointerdown=e=>{
  dragRange=range();$('chart').setPointerCapture(e.pointerId);scrub(e);
};
$('chart').onpointermove=e=>{if(dragRange)scrub(e)};
$('chart').onlostpointercapture=()=>{dragRange=null};
meter.oninput=()=>seek(Number(meter.value));
$('play').onclick=toggle;
$('prev').onclick=()=>seek(index-1);
$('next').onclick=()=>seek(index+1);
$('home').onclick=()=>seek(0);
$('end').onclick=()=>seek(last);
$('loop').onclick=()=>{movie.loop=!movie.loop;$('loop').setAttribute('aria-pressed',movie.loop)};
$('rate').onchange=()=>{movie.playbackRate=Number($('rate').value);$('play').focus({preventScroll:true})};
window.addEventListener('keydown',e=>{
  if(e.altKey||e.ctrlKey||e.metaKey||e.target.tagName==='SELECT')return;
  const go={ArrowLeft:()=>seek(index-1),ArrowRight:()=>seek(index+1),
            Home:()=>seek(0),End:()=>seek(last),Space:()=>{if(!e.repeat)toggle()}};
  if(Object.hasOwn(go,e.code)){e.preventDefault();go[e.code]()}
});
window.addEventListener('resize',()=>display(index));
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
display(0);
movie.src='data:video/mp4;base64,'+data.movie;
delete data.movie;
