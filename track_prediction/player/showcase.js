"use strict";
const $ = id => document.getElementById(id);
const D = JSON.parse($("data").textContent);
$("data").remove();
const {ticks, boxes, roads, tracks, meta} = D;
const movie = $("movie"), overlay = $("overlay"), last = ticks.length-1;
const keys = Object.keys(meta.trackers), methods = Object.keys(meta.models);
const names = Object.values(meta.trackers), labels = Object.values(meta.models);
const zones = ["calibrated","main"], roadNames = ["左侧道路","右侧主路"];
const metrics = {mean_m:"平均偏差",median_m:"中位数",p90_m:"第 90 百分位",per_id_m:"每车等权"};
const palette = ["#4be4c2","#78afff","#ffc071","#bf98ff"];
const [mint, blue, gold] = palette;
const horizons = [...new Set(D.samples.map(s=>s.h))].sort((a,b)=>a-b);
const clamp = (x,a,b)=>Math.max(a,Math.min(x,b));
const fmt = x=>x==null?"—":Number(x).toFixed(3);
const time = i=>ticks[i].toFixed(3);
const shortTime = t=>String(Math.floor(t/60)).padStart(2,"0")+":"+(t%60).toFixed(3).padStart(6,"0");
const cellName = n=>names[Math.floor(n/4)]+" · "+labels[n%4];
const state = (i,k,n=cell)=>tracks[n][i]?.[k];
const iconPaths = {
  screen:"M3 4h18v14H3z M8 21h8 M10 8l5 3-5 3z",
  bars:"M3 21V11h4v10z M10 21V3h4v18z M17 21V8h4v13z",
  pin:"M20 10q0 5-8 12Q4 15 4 10a8 8 0 1 1 16 0 M15 10a3 3 0 1 1-6 0a3 3 0 1 1 6 0",
  info:"M22 12a10 10 0 1 1-20 0a10 10 0 1 1 20 0 M12 11v6 M12 7v.3",
  expand:"M3 9V3h6 M15 3h6v6 M21 15v6h-6 M9 21H3v-6",
  layers:"M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5",
  play:"M6 3v18l15-9z",pause:"M5 4h4v16H5z M15 4h4v16h-4z",
  prev:"M5 5v14 M19 5L8 12l11 7z",next:"M19 5v14 M5 5l11 7-11 7z",
  loop:"M16 2l4 4-4 4 M20 6H8a5 5 0 0 0-5 5 M8 22l-4-4 4-4 M4 18h12a5 5 0 0 0 5-5",
  wave:"M2 14h5l4-11 4 18 3-10h4",
  grid:"M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
  award:"M19 9A7 7 0 1 1 5 9a7 7 0 1 1 14 0 M8 15L6 22l6-3 6 3-2-7",
  target:"M20 12a8 8 0 1 1-16 0a8 8 0 1 1 16 0 M12 1v5 M12 18v5 M1 12h5 M18 12h5 M14 12a2 2 0 1 1-4 0a2 2 0 1 1 4 0",
  left:"M15 5l-7 7 7 7",right:"M9 5l7 7-7 7",close:"M5 5l14 14M5 19L19 5",
  download:"M12 3v13 M6 10l6 6 6-6 M3 16v5h18v-5"
};
function icon(name){
  return '<svg viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="'+
    (["play","pause"].includes(name)?"currentColor":"none")+'" aria-hidden="true"><path d="'+iconPaths[name]+'"/></svg>';
}
document.querySelectorAll("[data-icon]").forEach(i=>i.innerHTML=icon(i.dataset.icon));
function options(id, entries, value){
  const el=$(id);
  el.replaceChildren(...entries.map(([key,name])=>new Option(name,key)));
  el.value=value;
}
function button(text, action, title=""){
  const b=document.createElement("button");
  b.textContent=text; b.title=title; b.onclick=action;
  return b;
}
function closest(list, i){
  return list.reduce((best,s)=>!best||Math.abs(s.i-i)<Math.abs(best.i-i)?s:best,null);
}
function nearest(t){
  let a=0,b=last;
  while(a<b){
    const m=(a+b)>>1;
    if(ticks[m]<t)a=m+1;else b=m;
  }
  return a>0 && t-ticks[a-1]<ticks[a]-t ? a-1:a;
}

let index=0, cell=0, h=horizons[0], zone="all", metric="mean_m";
let pin="", selected="", sample=null, held=null, marks=true, pool=[], atFrame;
let chartRange, detailsOpen=false, compare=false;
const modelBase=()=>cell-cell%4;
const zoneOK=z=>zone==="all"||zones[z]===zone;
const group=(seconds=h)=>D.summary.filter(r=>r.horizon_s===seconds&&r.zone===zone);
const stratum=r=>keys.indexOf(r.tracker)*4+methods.indexOf(r.model);
const allRoads=[["all","两路合计"],...zones.map((z,i)=>[z,roadNames[i]])];
const grids=$("matrix");
const summaryPoints=D.samples.slice().sort((a,b)=>a.i-b.i||Number(a.k)-Number(b.k));
function setFilters(){
  if(!group().length) zone="all";
  pool=summaryPoints.filter(s=>s.h===h&&zoneOK(s.z));
  atFrame=ticks.map(()=>[]);
  for(const s of pool) atFrame[s.i].push(s);
  const choices=allRoads.filter(([k])=>D.summary.some(r=>r.zone===k&&r.horizon_s===h));
  options("zone",choices,zone);
  options("zoneAll",allRoads,zone);
  for(const id of ["metric","metricAll"])options(id,Object.entries(metrics),metric);
  const cars=new Map();
  for(const s of pool)cars.set(s.k,s.z);
  options("car",[["","选择车辆"],...[...cars].map(([k,z])=>[k,"#"+k+" · "+roadNames[z]])],pin);
  $("marks").replaceChildren();
  for(let i=0;i<=last;i++){
    if(!atFrame[i].length)continue;
    const start=i;
    while(atFrame[i+1]?.length)i++;
    const mark=document.createElement("b");
    mark.style.left=(100*start/last)+"%";mark.style.width=(100*(i-start+1)/last)+"%";
    $("marks").append(mark);
  }
  drawMatrix();
}
function drawMatrix(){
  $("horizons").replaceChildren(...horizons.map(v=>{
    const b=button(v+" 秒",()=>changeScope(v,zone),"预测未来 "+v+" 秒");
    b.disabled=!group(v).length;
    if(b.disabled)b.title="该路段没有此时长的共同预测";
    b.setAttribute("aria-pressed",h===v);return b;
  }));
  const block=group().sort((a,b)=>stratum(a)-stratum(b)), vals=block.map(r=>r[metric]);
  const lo=Math.min(...vals), hi=Math.max(...vals);
  grids.replaceChildren(document.createElement("span"));
  for(const label of labels){
    const div=document.createElement("div"); div.className="th";
    for(const part of label.split(" + ")){
      const span=document.createElement("span");
      span.textContent=part==="卡尔曼"?"+ 卡尔曼":part; div.append(span);
    }
    grids.append(div);
  }
  vals.forEach((v,n)=>{
    if(n%4===0){
      const title=document.createElement("div");
      title.className="tr"+(n===modelBase()?" active":"");
      const [base, version]=names[n/4].split(" ");
      title.textContent=base==="LK"?"LK 光流":base;
      if(base==="CoTracker3"){const sub=document.createElement("small");sub.textContent=version;title.append(sub)}
      grids.append(title);
    }
    const caption=cellName(n)+"，"+metrics[metric]+" "+v.toFixed(4)+" 米";
    const b=button(fmt(v),()=>switchCase(n),caption);
    b.setAttribute("aria-pressed",cell===n);b.setAttribute("aria-label",caption);
    if(v===lo)b.className="best";
    b.style.setProperty("--cell","hsl("+Math.round(190+26*(v-lo)/(hi-lo||1))+" 38% "+(22-8*(v-lo)/(hi-lo||1))+"%)");
    grids.append(b);
  });
  $("count").textContent=block[0].n+" 次预测 · "+block[0].ids+" 个编号"+(zone==="all"&&!D.summary.some(r=>r.zone==="main"&&r.horizon_s===h)?" · 仅左侧":"");
  $("winner").textContent=cellName(vals.indexOf(lo)); $("score").textContent=lo.toFixed(4)+" m";

}
function switchCase(n){
  cell=n;drawMatrix();display(index);
}
function changeScope(seconds,road){
  h=seconds;zone=road;setFilters();
  const same=pool.filter(p=>p.k===selected);
  const next=closest(same.length?same:pool,sample?.i??index);
  go(next);
}
function example(k,seconds,t,n,auto=false){
  toggleCompare(k==="13");
  h=seconds;zone="all";cell=n;metric="mean_m";setFilters();
  const list=pool.filter(s=>s.k===k);
  go(closest(list.length?list:pool,nearest(t)),auto);
}
function go(s,auto=false){
  if(!s)return;
  selected=s.k;pin=auto?"":s.k; seek(s.i);
}
function findSample(step){
  if(sample){
    return pool[(pool.indexOf(sample)+step+pool.length)%pool.length];
  }
  return step>0?(pool.find(s=>s.i>=index)||pool[0]):(pool.findLast(s=>s.i<=index)||pool.at(-1));
}
function autoCar(){
  const current=atFrame[index];
  if(current.length)return current.find(s=>s.k===selected)?.k||current[0].k;
  const candidates=Object.entries(tracks[cell][index]).filter(([,r])=>zoneOK(r.z));
  return candidates.find(([k,r])=>k===selected&&r.v!=null)?.[0]||
    candidates.find(([,r])=>r.v!=null)?.[0]||candidates[0]?.[0]||"";
}

function project(m,[x,y]){
  const z=m[2][0]*x+m[2][1]*y+m[2][2];
  return m.slice(0,2).map(r=>(r[0]*x+r[1]*y+r[2])/z);
}
function bird(z,p){
  const [x,y]=project(roads[z].map,p);
  return [D.width+x,y];
}
function stroke(c,points,color,width=1,dash=[]){
  if(points.length<2)return;
  c.beginPath();c.setLineDash(dash);c.strokeStyle=color;c.lineWidth=width;
  for(const [x,y] of points)c.lineTo(x,y);
  c.stroke();c.setLineDash([]);
}
function dot(c,[x,y],r,color,diamond=false){
  c.save();c.translate(x,y);
  c.fillStyle=color;c.strokeStyle="#0b1624";c.lineWidth=1.8;
  c.beginPath();
  if(diamond){c.rotate(Math.PI/4);c.rect(-r*.8,-r*.8,r*1.6,r*1.6)}
  else c.arc(0,0,r,0,Math.PI*2);
  c.fill();c.stroke();c.restore();
}
function tag(c,x,y,text,ink,bg,size=22){
  c.font="600 "+size+"px Segoe UI, Microsoft YaHei, sans-serif";
  const w=c.measureText(text).width+20;
  c.fillStyle=bg;c.beginPath();c.roundRect(x,y,w,size+13,5);c.fill();
  c.fillStyle=ink;c.fillText(text,x+10,y+size+1);
}
const ctx=overlay.getContext("2d");
overlay.width=D.width+D.panel;overlay.height=D.height;
$("stage").style.aspectRatio=overlay.width+"/"+overlay.height;
function drawOverlay(){
  const c=ctx, W=D.width, P=D.panel/2, H=D.height;
  c.clearRect(0,0,W+D.panel,H);
  if(!marks)return;
  c.lineCap="round";c.lineJoin="round";
  for(const [z,road] of roads.entries()){
    const camera=D.camera[index][z];
    const x=W+P*z;
    if(camera){
      const poly=road.poly.map(p=>project(camera,p));
      c.save();c.beginPath();c.rect(0,0,W,H);c.clip();
      stroke(c,[...poly,poly[0]],z?"#a3cbfbd9":"#6af8dad9",2.4,[13,9]);
      c.restore();
    }
    c.save();c.beginPath();c.rect(x,0,P,H);c.clip();
    const scale=road.map[0][0];
    for(let y=road.map[1][2]%(5*scale);y<H;y+=5*scale){
      stroke(c,[[x+8,y],[x+P-8,y]],"#b4cee429",1.3);
    }
    stroke(c,[[x+1,0],[x+1,H]],"#243749",2);
    tag(c,x+20,12,roadNames[z],z?"#a6cdff":mint,"#101c2d",22);
    if(!camera)tag(c,x+60,H/2,"稳像缺失",gold,"#0c1624");
    stroke(c,[[x+26,H-30],[x+26+5*scale,H-30]],"#dae5f2",3);
    c.font="21px Segoe UI";c.fillStyle="#dfe9f3";c.fillText("5 m",x+38+5*scale,H-23);
    c.restore();
  }
  const row=tracks[cell][index];
  const ordered=Object.keys(boxes[index]).sort((a,b)=>Number(a===selected)-Number(b===selected));
  const slots=[];
  for(const k of [...ordered].reverse()){
    const b=row[k], active=k===selected;
    if(!b&&!active)continue;
    const [l,t,r,bt]=boxes[index][k], ink=active?mint:blue;
    const label="#"+k+(b?.v!=null?"  "+b.v.toFixed(1):"");
    c.font="600 23px Segoe UI";
    const w=c.measureText(label).width+21;
    const positions=[[l,t-38],[r-w,t-38],[r-w,bt+2],[l,bt+2],[r+4,t]];
    const fit=positions.find(([x,y])=>x>0&&x+w<W&&y>0&&y+36<H&&
      slots.every(o=>Math.abs(y-o.y)>37||x>o.x+o.w||x+w<o.x));
    const [x,y]=fit||[clamp(l,0,W-w),Math.max(0,t-38)];
    slots.push({x,y,w,ink,label,active});
  }
  for(const k of ordered){
    const [l,t,r,bt]=boxes[index][k];
    const b=row[k], active=k===selected, ink=active?mint:blue;
    if(!b&&!active){
      c.strokeStyle="#d7e7ffa6";c.lineWidth=1.6;c.strokeRect(l,t,r-l,bt-t);
      continue;
    }
    c.strokeStyle=active?"#071b21":ink;c.lineWidth=active?6:3;c.strokeRect(l,t,r-l,bt-t);
    if(active){
      c.lineWidth=3.5;c.strokeStyle=mint;c.strokeRect(l,t,r-l,bt-t);
      c.fillStyle="#4be4c21c";c.fillRect(l,t,r-l,bt-t);
    }
    if(!b)continue;
    const z=b.z, cam=D.camera[index][z];
    const history=[];
    for(let j=index;j>=0&&ticks[index]-ticks[j]<=1.2;j--){
      const prev=state(j,k);
      if(!prev||prev.s!==b.s||prev.z!==z)break;
      history.push(prev.p);
    }
    if(cam){
      c.save();c.beginPath();c.rect(0,0,W,H);c.clip();
      const trace=history.map(p=>project(cam,p));
      stroke(c,trace,"#0c1727ab",7);stroke(c,trace,ink,3.6);
      dot(c,trace[0],8,ink);
      c.restore();
    }
    c.save();c.beginPath();c.rect(W+z*P,54,P,H-108);c.clip();
    const here=bird(z,b.p);
    const trail=history.map(p=>bird(z,p));
    stroke(c,trail,"#071421",9);stroke(c,trail,ink,5);
    const origin=held&&active?state(held.i,k):b;
    const forecast=origin?.f[h];
    if(forecast){
      const start=bird(z,origin.p), dest=bird(z,forecast);
      stroke(c,[start,dest],"#152334",6,[10,10]);
      stroke(c,[start,dest],gold,3.5,[10,10]);
      if(active&&sample){
        const ref=bird(z,sample.ref);
        stroke(c,[dest,ref],"#ff7990",5);
        dot(c,ref,9,"#f3f9ff");
      }
      dot(c,dest,active?9:7,gold,true);
    }
    if(!held||!active)dot(c,here,9,ink);
    tag(c,clamp(here[0]+10,W+P*z+4,W+P*(z+1)-69),here[1]-37,"#"+k,ink,"#0a1524e6",21);
    c.restore();
  }
  for(const s of slots.reverse())tag(c,s.x,s.y,s.label,s.active?"#07251f":s.ink,s.active?mint:"#091726ed",23);
}
function surface(id){
  const el=$(id), {width:w,height:h}=el.getBoundingClientRect();
  const scale=Math.min(2,window.devicePixelRatio||1);
  const width=Math.max(1,Math.round(w*scale)),height=Math.max(1,Math.round(h*scale));
  if(el.width!==width||el.height!==height){el.width=width;el.height=height}
  const c=el.getContext("2d");c.setTransform(scale,0,0,scale,0,0);c.clearRect(0,0,w,h);
  c.font="12px Segoe UI, Microsoft YaHei, sans-serif";c.lineJoin="round";c.lineCap="round";
  return {c,w,h};
}
function magnify(s){
  const {c,w,h:height}=surface("detail");
  const base=modelBase(), active=cell%4;
  const models=compare?[0,1,2,3].sort((a,b)=>Number(a===active)-Number(b===active)):[active];
  const area=compare?w-142:w;
  const positions=models.map(m=>state(s.i,s.k,base+m).f[s.h]);
  const bounds=[...positions,s.ref];
  const x=bounds.map(p=>p[0]), y=bounds.map(p=>p[1]);
  const cx=(Math.max(...x)+Math.min(...x))/2, cy=(Math.max(...y)+Math.min(...y))/2;
  const scale=Math.max(.01,Math.min((area-46)/Math.max(.001,Math.max(...x)-Math.min(...x)),
                                (height-50)/Math.max(.001,Math.max(...y)-Math.min(...y))));
  const rough=22/scale, unit=10**Math.floor(Math.log10(rough));
  const step=([1,2,5,10].find(v=>v*unit>=rough)||10)*unit, gap=step*scale;
  const pos=([u,v])=>[area/2+(u-cx)*scale,height/2-(v-cy)*scale];
  const ref=pos(s.ref);
  for(let u=area/2%gap;u<area;u+=gap)stroke(c,[[u,0],[u,height]],"#1c2b3c");
  for(let v=height/2%gap;v<height;v+=gap)stroke(c,[[0,v],[area,v]],"#1c2b3c");
  models.forEach((m,i)=>{
    const a=pos(positions[i]), color=compare?palette[m]:gold;
    stroke(c,[a,ref],compare?color:"#ff8a9c",m===active?2.5:1.2);
    dot(c,a,m===active?6:4.3,color,true);
  });
  dot(c,ref,5,"#f2f8ff");
  c.textAlign="left";c.fillStyle=compare?"#abc1d8":gold;c.fillText("◆ 预测",9,15);
  c.fillStyle="#e1ebf3";c.fillText("● 观测",63,15);
  c.fillStyle="#8da3bb";c.textAlign="right";c.fillText("每格 "+Number(step.toPrecision(3))+" m",area-9,height-7);
  if(compare){
    for(let m=0;m<4;m++){
      const row=$("alternatives").children[m];
      row.setAttribute("aria-pressed",m===active);
      row.lastChild.textContent=fmt(s.e[base+m]);
    }
  }
}
function toggleCompare(enabled){
  compare=enabled;
  $("compare").textContent=enabled?"单组放大":"四组同看";
  $("compare").setAttribute("aria-pressed",enabled);
}
labels.forEach((label,m)=>{
  const b=button("",()=>switchCase(modelBase()+m),label+" · 终点偏差（米）");
  b.style.setProperty("--c",palette[m]);
  b.append(label.replace(" + 卡尔曼","+滤波"),document.createElement("strong"));
  $("alternatives").append(b);
});
$("compare").onclick=()=>{toggleCompare(!compare);display(index)};

const legendValues=[];
labels.forEach((label,m)=>{
  const b=button("",()=>switchCase(modelBase()+m),"切换到"+label);
  b.style.setProperty("--c",palette[m]);
  const val=document.createElement("strong");legendValues.push(val);
  b.append(document.createElement("b"),label,val);$("series").append(b);
});
const trackIndex=tracks.map(run=>{
  const groups=new Map();
  run.forEach((row,i)=>{
    for(const [k,p] of Object.entries(row)){
      if(p.v==null)continue;
      if(!groups.has(k))groups.set(k,[]);
      groups.get(k).push(i);
    }
  });
  return groups;
});
function chart(){
  const {c,w,h:height}=surface("chart");
  const base=modelBase(), origin=sample?.i??index;
  const lines=methods.map((_,m)=>trackIndex[base+m].get(selected)||[]);
  const frames=lines.flat();
  const values=lines.flatMap((line,m)=>line.map(i=>state(i,selected,base+m).v));
  legendValues.forEach((el,m)=>{
    const v=state(origin,selected,base+m)?.v;
    el.textContent=v==null?"—":v.toFixed(1);el.parentElement.setAttribute("aria-pressed",m===cell%4);
  });
  $("chartEmpty").hidden=frames.length>0;
  if(!frames.length){
    $("chartEmpty").textContent=selected?"该编号在测速区内没有速度记录":"当前没有可测速车辆，可点击「多车同框」";
    chartRange=null;return;
  }
  const start=ticks[Math.min(...frames)],end=ticks[Math.max(...frames)];
  const y0=Math.max(0,Math.floor(Math.min(...values)-.5)),y1=Math.ceil(Math.max(...values)+.5);
  const left=41,right=w-25,bottom=height-23;
  chartRange={left,right,start,end};
  const x=i=>left+(ticks[i]-start)/(end-start||1)*(right-left);
  const y=v=>bottom-(v-y0)/(y1-y0)*(bottom-10);
  c.fillStyle="#98acc2";c.textAlign="right";
  for(let i=0;i<=3;i++){
    const v=y0+(y1-y0)*i/3;
    stroke(c,[[left,y(v)],[right,y(v)]],"#29384a");
    c.fillText(v.toFixed(y1-y0<8?1:0),left-8,y(v)+4);
  }
  c.textAlign="center";
  const n=w<550?3:6;
  for(let j=0;j<=n;j++){
    c.fillText((start+(end-start)*j/n).toFixed(2)+"s",left+(right-left)*j/n,height-4);
  }
  if(sample){
    c.fillStyle="#4be4c20c";
    c.fillRect(x(sample.i),8,x(sample.j)-x(sample.i),bottom-8);
    stroke(c,[[x(sample.j),7],[x(sample.j),bottom]],"#93abc6",1.3,[4,4]);
  }
  const active=cell%4;
  for(const m of [0,1,2,3].sort((a,b)=>Number(a===active)-Number(b===active))){
    const color=palette[m], run=[];
    const flush=()=>{
      if(run.length>1)stroke(c,run,color,m===active?2.8:1.6);
      else if(run.length)dot(c,run[0],2,color);
      run.length=0;
    };
    c.globalAlpha=m===active?1:.7;
    let prev=-1,segment;
    for(const i of lines[m]){
      const b=state(i,selected,base+m);
      if(i!==prev+1||b.s!==segment)flush();
      run.push([x(i),y(b.v)]);prev=i;segment=b.s;
    }
    flush();c.globalAlpha=1;
  }
  if(ticks[origin]>=start&&ticks[origin]<=end){
    stroke(c,[[x(origin),5],[x(origin),bottom]],"#d8ebff",1.2);
    const speed=state(origin,selected)?.v;
    if(speed!=null)dot(c,[x(origin),y(speed)],5,palette[active]);
  }
}
function display(i){
  index=clamp(i,0,last);
  if(detailsOpen)return;
  selected=held?.k||pin||autoCar();
  sample=held||atFrame[index].find(p=>p.k===selected)||null;
  const b=state(index,selected), origin=held?state(held.i,selected):b;
  $("seek").value=index;$("seek").style.setProperty("--fill",100*index/last+"%");
  $("clock").textContent=shortTime(ticks[index]);
  $("frame").textContent="第 "+(index+1)+" / "+ticks.length+" 帧";
  $("prev").disabled=index===0;$("next").disabled=index===last;
  $("auto").setAttribute("aria-pressed",!pin);
  $("car").value=selected;
  if($("car").selectedIndex===-1){
    $("car").add(new Option("#"+selected+" · 无共同样本",selected));
    $("car").value=selected;
  }
  $("speedLabel").textContent=sample?"起点车速":"当前车速";
  $("speed").textContent=origin?.v==null?"—":origin.v.toFixed(1);
  $("error").textContent=fmt(sample?.e[cell]);
  $("focus").textContent=(selected?"#"+selected:"未选车")+" · "+
    (origin?roadNames[origin.z]:selected?"仅追踪":"等待进入测速区")+" · "+cellName(cell);
  $("cameraTag").textContent=held?"目标帧 · #"+held.k+" / "+time(held.i)+" s 发出预测":cellName(cell)+"  /  +"+h+" s";
  $("alternatives").hidden=!compare||!sample;
  $("compare").disabled=!sample;
  $("missing").hidden=!!sample;
  $("target").disabled=!sample;
  $("target").textContent=held?"回到起点":"查看目标帧";
  $("sampleCount").textContent=(sample?pool.indexOf(sample)+1:"—")+" / "+pool.length;
  if(sample){
    $("interval").textContent=time(sample.i)+" → "+time(sample.j)+" s";
    magnify(sample);
  }else{
    $("reason").textContent=pin&&!boxes[index][pin]?"所选车辆当前不在画面中":
      b&&!zoneOK(b.z)?"这辆车不在所选路段":b?"当前帧没有 "+h+" 秒的共同预测":"当前没有可比的运动记录";
    $("interval").textContent="预测时长 "+h+" s";
  }
  drawOverlay();chart();
}

function pause(){movie.pause()}
function seek(i,comparison=null){
  pause();held=comparison;
  i=clamp(i,0,last);
  if(movie.readyState>=1)movie.currentTime=ticks[i]+(i===last?0:(ticks[i+1]-ticks[i])*.25);
  display(i);
}
function toggle(){
  if(!movie.paused){pause();return}
  held=null;
  if(index===last)seek(0);
  display(index);
  movie.play().catch(err=>{
    if(err.name!=="AbortError")failure("无法播放，请使用 Chrome 或 Edge 打开本地 HTML。");
  });
}
function failure(msg){$("loading").hidden=false;$("loading").textContent=msg}
function playIcon(){
  $("play").firstElementChild.innerHTML=icon(movie.paused?"play":"pause");
  $("play").setAttribute("aria-label",movie.paused?"播放":"暂停");
}
movie.onplay=movie.onpause=playIcon;
movie.onended=()=>display(last);
movie.onerror=()=>failure("视频解码失败，请使用支持 H.264 的浏览器。");
movie.onloadedmetadata=()=>seek(index,held);
movie.onseeked=()=>{$("loading").hidden=true};
movie.onloadeddata=()=>{$("loading").hidden=true};
movie.loop=true;
if(movie.requestVideoFrameCallback){
  function sync(now,frame){
    if(!movie.paused&&!movie.seeking)display(nearest(frame.mediaTime));
    movie.requestVideoFrameCallback(sync);
  }
  movie.requestVideoFrameCallback(sync);
}else movie.ontimeupdate=()=>{if(!movie.paused&&!movie.seeking)display(nearest(movie.currentTime))};

$("duration").textContent="/ "+shortTime(ticks[last]);
$("seek").max=last;
$("seek").oninput=e=>seek(+e.target.value);
$("prev").onclick=()=>seek(index-1);
$("next").onclick=()=>seek(index+1);
$("play").onclick=toggle;
$("loop").onclick=()=>{movie.loop=!movie.loop;$("loop").setAttribute("aria-pressed",movie.loop)};
$("rate").onchange=e=>{movie.playbackRate=+e.target.value;e.target.blur()};
$("layers").onclick=()=>{marks=!marks;$("layers").setAttribute("aria-pressed",marks);drawOverlay()};
$("back").onclick=()=>go(findSample(-1));
$("ahead").onclick=()=>go(findSample(1));
$("jump").onclick=()=>{
  const same=pool.filter(s=>s.k===selected);
  go(closest(same.length?same:pool,index));
};
$("target").onclick=()=>{
  if(!sample)return;
  pin=sample.k;
  if(held)seek(held.i);else seek(sample.j,sample);
};
$("busy").onclick=()=>example("44",.5,37.9,0,true);
$("noise").onclick=()=>example("13",.5,12.233333,2);
$("long").onclick=()=>example("44",2,37.2,0);
$("zone").onchange=e=>changeScope(h,e.target.value);
$("metric").onchange=e=>{metric=e.target.value;drawMatrix()};
$("auto").onclick=()=>{pin="";held=null;display(index)};
$("car").onchange=e=>{
  const k=e.target.value;
  if(!k){$("auto").click();return}
  const list=pool.filter(s=>s.k===k);
  if(list.length)go(closest(list,index));
  else {pin=k;seek(trackIndex[cell].get(k)?.[0]??boxes.findIndex(r=>r[k]))}
};
overlay.onclick=e=>{
  const rect=overlay.getBoundingClientRect();
  const x=(e.clientX-rect.left)*overlay.width/rect.width,y=(e.clientY-rect.top)*overlay.height/rect.height;
  const hits=[];
  for(const [k,[l,t,r,b]] of Object.entries(boxes[index])){
    if(x>=l&&x<=r&&y>=t&&y<=b)hits.push([(r-l)*(b-t),k]);
    const s=state(index,k);
    if(s){
      const [u,v]=bird(s.z,s.p);
      if(Math.hypot(u-x,v-y)<25)hits.push([0,k]);
    }
  }
  if(!hits.length||!marks){toggle();return}
  pause();held=null;pin=hits.sort((a,b)=>a[0]-b[0])[0][1];display(index);
};
let drag=null;
function scrubChart(e){
  const rect=$("chart").getBoundingClientRect();
  const p=clamp((e.clientX-rect.left-drag.left)/(drag.right-drag.left),0,1);
  seek(nearest(drag.start+p*(drag.end-drag.start)));
}
$("chart").onpointerdown=e=>{
  if(!chartRange)return;
  pin=selected;drag=chartRange;$("chart").setPointerCapture(e.pointerId);scrubChart(e);
};
$("chart").onpointermove=e=>{if(drag)scrubChart(e)};
$("chart").onlostpointercapture=()=>{drag=null};

function showResults(open){
  pause();detailsOpen=open;
  $("showReplay").setAttribute("aria-pressed",!open);$("showResults").setAttribute("aria-pressed",open);
  $("results").hidden=!open;$("replay").hidden=open;
  if(open)overview();else display(index);
  window.scrollTo(0,0);
}
function overview(){
  const available=horizons.filter(v=>group(v).length);
  const cols=available.map(v=>group(v).sort((a,b)=>stratum(a)-stratum(b)));
  const values=cols.map(col=>col.map(r=>r[metric]));
  options("zoneAll",allRoads,zone);options("metricAll",Object.entries(metrics),metric);
  $("summaryText").textContent=metrics[metric]+" · "+$("zoneAll").selectedOptions[0].text+
    " · "+(available.length===horizons.length?"各时长分别取共同样本":"仅显示有共同样本的时长");
  const table=$("records");table.replaceChildren();
  const head=table.createTHead().insertRow(),body=table.createTBody();
  for(const name of ["追踪器","运动估计",...available.map(v=>"预测 "+v+" 秒")]){
    const th=document.createElement("th");th.scope="col";th.textContent=name;head.append(th);
  }
  cols.forEach((col,j)=>{
    const count=document.createElement("small");
    count.textContent=col[0].ids+" 个编号 · "+col[0].n+" 次";
    head.cells[j+2].append(count);
  });
  for(let n=0;n<16;n++){
    const row=body.insertRow();
    if(n%4===0){
      row.className="divider";
      const name=row.insertCell();name.rowSpan=4;name.textContent=names[n/4];
    }
    row.insertCell().textContent=labels[n%4];
    values.forEach((vals,j)=>{
      const v=vals[n],seconds=available[j];
      const b=button(v.toFixed(4),()=>{
        cell=n;showResults(false);changeScope(seconds,zone);
      },cellName(n)+" · "+seconds+" 秒 · 查看回放");
      b.style.setProperty("--w",100*v/(Math.max(...vals)||1)+"%");
      b.classList.toggle("best",v===Math.min(...vals));
      b.classList.toggle("selected",n===cell&&seconds===h);
      row.insertCell().append(b);
    });
  }
  const bars=$("modelBars");bars.replaceChildren();
  const means=values.map(vals=>methods.map((_,m)=>keys.reduce((sum,t,i)=>sum+vals[i*4+m],0)/4));
  means.forEach((series,j)=>{
    const title=document.createElement("h3");title.textContent="预测 "+available[j]+" 秒";bars.append(title);
    series.forEach((v,m)=>{
      const el=document.createElement("div");el.className="barLine";
      const a=document.createElement("span"),b=document.createElement("b"),val=document.createElement("span");
      a.textContent=labels[m];b.append(document.createElement("i"));val.textContent=fmt(v);
      b.style.setProperty("--w",100*v/(Math.max(...series)||1)+"%");b.style.setProperty("--c",palette[m]);
      el.append(a,b,val);bars.append(el);
    });
  });
  const findings=$("findings");findings.replaceChildren();
  const note=t=>{const p=document.createElement("p");p.textContent=t;findings.append(p)};
  const top=values[0], low=Math.min(...top);
  note(available[0]+" 秒的"+metrics[metric]+"最低值为 "+low.toFixed(4)+" 米，来自 "+cellName(top.indexOf(low))+"。");
  if(zone==="all"&&metric==="mean_m"){
    note("在 "+available[0]+" 秒这组中，四个追踪器的匀加速平均偏差为 "+fmt(means[0][2])+" 米，加入卡尔曼滤波后为 "+fmt(means[0][3])+" 米。");
    const stable=D.stability.find(r=>r.case==="lk_cv");
    if(stable)note("LK 匀速的 "+stable.adjacent+" 对相邻帧中，速度变化绝对值平均为 "+fmt(stable.mean_step_kmh)+" km/h，包含真实运动变化和测量波动。");
  }
  if(zone==="main"&&available.length===1)note("右侧主路在更长的预测时长下没有 16 组都能验证的样本。");
  const thin=cols.map((col,i)=>col[0].ids<5?available[i]+" 秒":null).filter(Boolean);
  if(thin.length)note(thin.join("、")+"的共同样本覆盖不足 5 个编号。连续多帧可能来自同一辆车，排名只供这段视频参考。");
}
$("showResults").onclick=()=>showResults(true);
$("showReplay").onclick=()=>showResults(false);
$("zoneAll").onchange=e=>{
  zone=e.target.value;
  if(!group().length)h=horizons.find(v=>group(v).length);
  setFilters();held=null;pin="";overview();
};
$("metricAll").onchange=e=>{metric=e.target.value;setFilters();overview()};
$("export").onclick=()=>{
  const rows=[["路段","预测时长（秒）","追踪器","运动估计","共同样本","编号数","均值（米）","中位数（米）","P90（米）","每车等权（米）"]];
  for(const v of horizons)for(const r of group()){
    rows.push([$("zoneAll").selectedOptions[0].text,v,meta.trackers[r.tracker],meta.models[r.model],
      r.n,r.ids,...Object.keys(metrics).map(k=>r[k].toFixed(6))]);
  }
  const file=new Blob(["\ufeff"+rows.map(r=>r.join(",")).join("\r\n")],{type:"text/csv;charset=utf-8"});
  const a=document.createElement("a");a.download="motion16_"+zone+".csv";a.href=URL.createObjectURL(file);
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
$("source").textContent="青岛滨海公路 · 鳌山卫站附近，第三段实拍。全片 "+
  ticks.length.toLocaleString("zh-CN")+" 帧，末帧位于 "+ticks[last].toFixed(1)+" 秒。";
$("method").textContent="同一预测时长内，16 组都要在同一编号、同一路段、同一时刻发出预测，并在各自的连续轨迹内找到目标帧。"+
  (meta.excluded.length?"排除停放车辆 #"+meta.excluded.join("、#")+"。":"")+"共核对 "+D.samples.length+" 次共同预测。";
$("help").onclick=()=>{pause();$("about").showModal()};
$("close").onclick=()=>$("about").close();
$("full").onclick=async()=>{
  try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()}
  catch{$("full").title="当前浏览器限制全屏，请按 F11"}
};
document.addEventListener("fullscreenchange",()=>{
  $("full").title=document.fullscreenElement?"退出全屏":"全屏展示";
  $("full").setAttribute("aria-label",$("full").title);
});
document.addEventListener("visibilitychange",()=>{if(document.hidden)pause()});
window.addEventListener("keydown",e=>{
  if(detailsOpen||$("about").open||e.altKey||e.ctrlKey||e.metaKey||e.target.tagName==="SELECT")return;
  const action={Space:()=>{if(!e.repeat)toggle()},ArrowLeft:()=>seek(index-1),
    ArrowRight:()=>seek(index+1),Home:()=>seek(0),End:()=>seek(last)};
  if(Object.hasOwn(action,e.code)){e.preventDefault();action[e.code]()}
});
new ResizeObserver(()=>{if(!detailsOpen)display(index)}).observe($("chartWrap"));
example("44",.5,37.9,0,true);
// Decode once into a local Blob. Seeking never needs a web server or external media.
function loadMovie(){
  const raw=atob($("media").textContent);
  $("media").remove();
  const chunks=[];
  for(let offset=0;offset<raw.length;offset+=524288){
    const part=raw.slice(offset,offset+524288), bytes=new Uint8Array(part.length);
    for(let i=0;i<bytes.length;i++)bytes[i]=part.charCodeAt(i);
    chunks.push(bytes);
  }
  movie.src=URL.createObjectURL(new Blob(chunks,{type:"video/mp4"}));
}
loadMovie();
