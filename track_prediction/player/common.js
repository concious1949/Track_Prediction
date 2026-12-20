'use strict';
const $ = id => document.getElementById(id);

const clamp = (n, min, max) => Math.max(min, Math.min(max, n));
const seconds = t => t.toFixed(3) + ' s';
const fmt = n => n.toFixed(n < 0.1 ? 3 : 2);

const palette = {track:'#40f0c2', obs:'#008e78', pred:'#ffb03a', err:'#e92d61', dark:'#0c2a3b'};

function line(c, points, color, width, dash=[]) {
  if (points.length < 2) return;
  c.beginPath();
  c.setLineDash(dash);
  points.forEach(([x,y],i) => i ? c.lineTo(x,y) : c.moveTo(x,y));
  c.lineJoin = 'round';
  c.lineCap = 'round';
  c.strokeStyle = color;
  c.lineWidth = width;
  c.stroke();
  c.setLineDash([]);
}

function dot(c, [x,y], radius, fill, stroke='#fff', width=2) {
  c.beginPath(); c.arc(x,y,radius,0,Math.PI*2);
  c.fillStyle=fill; c.fill();
  c.strokeStyle=stroke; c.lineWidth=width; c.stroke();
}

function connector(c, p, q, radius) {
  line(c,[p,q],'#fff',5);
  line(c,[p,q],palette.err,3);
  c.save();
  c.translate(...p); c.rotate(Math.PI/4);
  c.fillStyle=palette.pred; c.strokeStyle=palette.dark; c.lineWidth=1.5;
  const r = radius*.85;
  c.fillRect(-r,-r,2*r,2*r); c.strokeRect(-r,-r,2*r,2*r);
  c.restore();
  dot(c,q,radius,palette.obs);
}


// Use CSS pixels for labels, and the device pixel ratio for crisp traces.
function surface(id) {
  const canvas=$(id), w=canvas.clientWidth, h=canvas.clientHeight;
  const ratio=window.devicePixelRatio||1;
  canvas.width=Math.round(w*ratio); canvas.height=Math.round(h*ratio);
  const c=canvas.getContext('2d');
  c.scale(ratio,ratio);
  return {c,w,h};
}


function buttons(parent,labels,selected,action) {
  parent.replaceChildren();
  labels.forEach((label,i)=>{
    const el=document.createElement('button');
    el.textContent=label;el.setAttribute('aria-pressed',i===selected);
    el.onclick=()=>{
      [...parent.children].forEach(b=>b.setAttribute('aria-pressed',b===el));
      action(i);
    };
    parent.append(el);
  });
}
