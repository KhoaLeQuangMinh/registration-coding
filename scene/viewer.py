"""Self-contained interactive 3D page (WebGL2, no internet needed) for a rebuilt CT scene."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import numpy as np


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def _rgb(hex_color: str) -> list[float]:
    h = hex_color.lstrip("#")
    return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def write_html(path: Path, meshes, summary: dict, contacts, free) -> None:
    liver = next(m for m in meshes if m.name == "liver")
    centre = liver.vertices.mean(0)
    classes = [(c[0], c[3]) for c in contacts] + [free]
    pct = summary.get("liver_contacts_percent", {})
    items = []
    for m in meshes:
        d = {"name": m.name, "pos": _b64((m.vertices - centre).astype(np.float32)),
             "idx": _b64(m.faces.astype(np.uint32)), "color": _rgb(m.color), "opacity": m.opacity,
             "visible": m.name not in ("small bowel", "heart"), "info": m.info}
        if m.vertex_class is not None:
            cols = np.array([_rgb(classes[c][1]) for c in m.vertex_class], np.float32)
            d["vcol"] = _b64(cols)
        items.append(d)
    data = json.dumps({"meshes": items, "classes": [{"name": n, "color": c, "pct": pct.get(n, 0)} for n, c in classes]})
    title = f"TotalSegmentator {summary['case']}: the liver and its neighbours"
    cut = summary.get("body_cut_by_scan_edge_at_liver_level", {})
    note = ("The scan's field of view cuts the body's sides at liver level, so the body outline is open there."
            if cut.get("left/right") else "")
    slices = base64.b64encode(summary["_slices_png"]).decode() if "_slices_png" in summary else ""
    page = TEMPLATE.replace("__SLICES__", slices).replace("__TITLE__", html.escape(title)).replace("__DATA__", data).replace(
        "__SURF__", str(summary.get("liver_surface_cm2", ""))).replace("__NOTE__", html.escape(note))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page)


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root { color-scheme: light dark; --bg:#f7f6f3; --panel:#ffffff; --ink:#1f1f1f; --muted:#6b6b6b; --border:#e2dfd8; }
@media (prefers-color-scheme: dark) { :root { --bg:#16171a; --panel:#1f2024; --ink:#ececec; --muted:#a0a0a0; --border:#34353a; } }
* { box-sizing: border-box; }
body { margin:0; font: 14px/1.45 system-ui, -apple-system, Segoe UI, sans-serif; background:var(--bg); color:var(--ink);
       display:grid; grid-template-columns: 1fr 330px; grid-template-rows: 100vh auto; }
#ct { grid-column: 1 / -1; padding: 8px 24px 32px; border-top:1px solid var(--border); background:var(--panel); }
#ct img { width:100%; max-width:1540px; display:block; border-radius:6px; background:#000; }
#ct p { max-width: 900px; }
#view { position:relative; }
canvas { width:100%; height:100%; display:block; cursor:grab; }
canvas:active { cursor:grabbing; }
#views { position:absolute; top:12px; left:12px; display:flex; gap:6px; }
#views button { font:inherit; padding:5px 10px; border:1px solid var(--border); background:var(--panel); color:var(--ink);
                border-radius:6px; cursor:pointer; }
#hint { position:absolute; bottom:10px; left:12px; color:var(--muted); font-size:12px; }
aside { background:var(--panel); border-left:1px solid var(--border); padding:16px 18px; overflow:auto; }
h1 { font-size:16px; margin:0 0 6px; } h2 { font-size:13px; margin:18px 0 6px; text-transform:uppercase;
     letter-spacing:.04em; color:var(--muted); }
p { margin:6px 0; color:var(--muted); }
label { display:flex; align-items:center; gap:8px; padding:2px 0; cursor:pointer; }
.sw { width:12px; height:12px; border-radius:3px; flex:none; border:1px solid rgba(0,0,0,.15); }
.row { display:flex; align-items:center; gap:8px; padding:2px 0; }
.row .v { margin-left:auto; font-variant-numeric: tabular-nums; color:var(--muted); }
.bar { height:4px; border-radius:2px; margin:0 0 4px 20px; }
</style></head>
<body>
<div id="view"><canvas id="c"></canvas>
  <div id="views"><button data-v="front">Front</button><button data-v="right">Patient's right</button>
  <button data-v="back">Back</button><button data-v="top">From the head</button><button data-v="below">From below</button></div>
  <div id="hint">Drag to rotate · Shift-drag to pan · Scroll to zoom</div></div>
<aside>
  <h1>__TITLE__</h1>
  <p>Built straight from the CT and its segmentation masks: nothing simulated, nothing moved. Patient lying on
     their back, as scanned. __NOTE__</p>
  <h2>Open the body</h2>
  <label style="display:block">Cut away the front (skin, wall, ribs, lungs, diaphragm):
    <input id="cut" type="range" min="0" max="100" value="45" style="width:100%"></label>
  <p id="cutv"></p>
  <h2>What the liver touches</h2>
  <p>Each point of the liver surface (__SURF__ cm²) coloured by the neighbour it touches. These are the real anchors
     and supports the simulation should use.</p>
  <div id="contacts"></div>
  <h2>Structures</h2>
  <div id="layers"></div>
</aside>
<section id="ct">
  <h2>Check against the CT</h2>
  <p>The abdominal wall and diaphragm are not in TotalSegmentator; they are derived from the CT (scene/wall.py).
     Here they are drawn on the real slices: fat under the skin, then the muscle wall, then the cavity; the
     diaphragm sits on the liver dome, under the lungs.</p>
  <img alt="CT slices with the derived layers" src="data:image/png;base64,__SLICES__">
</section>
<script>
const DATA = __DATA__;
const cv = document.getElementById('c');
const gl = cv.getContext('webgl2', {antialias:true});
if (!gl) document.getElementById('view').innerHTML = '<p style="padding:20px">This page needs WebGL2.</p>';
const dec = (b, T) => { const s = atob(b), u = new Uint8Array(s.length); for (let i=0;i<s.length;i++) u[i]=s.charCodeAt(i); return new T(u.buffer); };

const VS = `#version 300 es
in vec3 p; in vec3 n; in vec3 col; uniform mat4 mvp, mv; out vec3 vn; out vec3 vc; out vec3 vp; out float wy;
void main(){ vec4 q = mv*vec4(p,1.); vp=q.xyz; vn = mat3(mv)*n; vc=col; wy=p.y; gl_Position = mvp*vec4(p,1.); }`;
const FS = `#version 300 es
precision highp float; in vec3 vn; in vec3 vc; in vec3 vp; in float wy; uniform float a; uniform float clipY; out vec4 o;
void main(){ if (wy > clipY) discard; vec3 N = normalize(vn); if (!gl_FrontFacing) N = -N; vec3 L = normalize(vec3(.3,.5,1.)); vec3 V = normalize(-vp);
  float d = max(dot(N,L),0.), s = pow(max(dot(N, normalize(L+V)),0.), 40.)*.25;
  o = vec4(vc*(.35+.7*d)+s, a); }`;
function sh(t, s){ const x=gl.createShader(t); gl.shaderSource(x,s); gl.compileShader(x);
  if(!gl.getShaderParameter(x,gl.COMPILE_STATUS)) throw gl.getShaderInfoLog(x); return x; }
const prog = gl.createProgram(); gl.attachShader(prog, sh(gl.VERTEX_SHADER,VS)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER,FS));
gl.linkProgram(prog); gl.useProgram(prog);
const U = n => gl.getUniformLocation(prog, n), A = n => gl.getAttribLocation(prog, n);

const meshes = DATA.meshes.map(m => {
  const P = dec(m.pos, Float32Array), I = dec(m.idx, Uint32Array), N = new Float32Array(P.length);
  for (let t=0;t<I.length;t+=3){ const a=I[t]*3,b=I[t+1]*3,c=I[t+2]*3;
    const ux=P[b]-P[a],uy=P[b+1]-P[a+1],uz=P[b+2]-P[a+2], vx=P[c]-P[a],vy=P[c+1]-P[a+1],vz=P[c+2]-P[a+2];
    const nx=uy*vz-uz*vy, ny=uz*vx-ux*vz, nz=ux*vy-uy*vx;
    for (const k of [a,b,c]){ N[k]+=nx; N[k+1]+=ny; N[k+2]+=nz; } }
  let C; if (m.vcol) C = dec(m.vcol, Float32Array); else { C = new Float32Array(P.length); for (let i=0;i<C.length;i+=3) C.set(m.color,i); }
  const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
  for (const [name, arr] of [['p',P],['n',N],['col',C]]) { const b=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,b);
    gl.bufferData(gl.ARRAY_BUFFER,arr,gl.STATIC_DRAW); const l=A(name); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l,3,gl.FLOAT,false,0,0); }
  const ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, I, gl.STATIC_DRAW);
  let cx=0,cy=0,cz=0; for (let i=0;i<P.length;i+=3){cx+=P[i];cy+=P[i+1];cz+=P[i+2];} const n=P.length/3;
  return {...m, vao, count:I.length, centre:[cx/n,cy/n,cz/n]};
});

// Camera: orbit around the liver centre. World = RAS mm (x: patient right, y: front, z: head).
let yaw = 0, pitch = 0, dist = 650, pan = [0,0];
const clipMeshes = meshes.filter(m=>m.info.clip);
let yTop = -1e9; for (const m of clipMeshes){ const P=dec(m.pos,Float32Array); for(let i=1;i<P.length;i+=3) if(P[i]>yTop) yTop=P[i]; }
const yLiverBack = (()=>{ const P=dec(meshes.find(m=>m.name==='liver').pos,Float32Array); let y=1e9; for(let i=1;i<P.length;i+=3) y=Math.min(y,P[i]); return y; })();
let clipY = 0;
const VIEWS = {front:[0,0], right:[Math.PI/2,0], back:[Math.PI,0], top:[0,Math.PI/2-0.01], below:[0,-Math.PI/2+0.01]};
function mul(a,b){ const o=new Float32Array(16); for(let i=0;i<4;i++)for(let j=0;j<4;j++){let s=0;for(let k=0;k<4;k++)s+=a[k*4+j]*b[i*4+k];o[i*4+j]=s;} return o; }
function matrices(){
  const w=cv.clientWidth, h=cv.clientHeight, f=1/Math.tan(0.35), near=10, far=4000;
  const Pm=new Float32Array([f*h/w,0,0,0, 0,f,0,0, 0,0,(far+near)/(near-far),-1, 0,0,2*far*near/(near-far),0]);
  // Base: look at the patient's front (from +y, anterior), head (+z) up.
  const base = new Float32Array([-1,0,0,0, 0,0,1,0, 0,1,0,0, 0,0,0,1]);   // patient right (+x) -> screen left, head (+z) -> up, front (+y) -> towards viewer
  const cy=Math.cos(yaw), sy=Math.sin(yaw), cp=Math.cos(pitch), sp=Math.sin(pitch);
  const Ry = new Float32Array([cy,0,-sy,0, 0,1,0,0, sy,0,cy,0, 0,0,0,1]);
  const Rx = new Float32Array([1,0,0,0, 0,cp,sp,0, 0,-sp,cp,0, 0,0,0,1]);
  const T = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, pan[0],pan[1],-dist,1]);
  const MV = mul(T, mul(Rx, mul(Ry, base)));
  return {MV, MVP: mul(Pm, MV)};
}
function draw(){
  const dpr = devicePixelRatio||1; cv.width=cv.clientWidth*dpr; cv.height=cv.clientHeight*dpr; gl.viewport(0,0,cv.width,cv.height);
  const dark = matchMedia('(prefers-color-scheme: dark)').matches; const bg = dark?[.086,.09,.10]:[.97,.965,.953];
  gl.clearColor(...bg,1); gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST);
  const {MV, MVP} = matrices(); gl.uniformMatrix4fv(U('mv'),false,MV); gl.uniformMatrix4fv(U('mvp'),false,MVP);
  const depth = m => { const c=m.centre; return MV[2]*c[0]+MV[6]*c[1]+MV[10]*c[2]+MV[14]; };
  const vis = meshes.filter(m=>m.visible), opaque = vis.filter(m=>m.opacity>=1), trans = vis.filter(m=>m.opacity<1).sort((a,b)=>depth(a)-depth(b));
  gl.disable(gl.BLEND); gl.depthMask(true);
  const setClip = m => gl.uniform1f(U('clipY'), m.info.clip ? clipY : 1e9);
  for (const m of opaque){ setClip(m); gl.uniform1f(U('a'),1); gl.bindVertexArray(m.vao); gl.drawElements(gl.TRIANGLES,m.count,gl.UNSIGNED_INT,0); }
  gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
  for (const m of trans){ setClip(m); gl.uniform1f(U('a'),m.opacity); gl.bindVertexArray(m.vao); gl.drawElements(gl.TRIANGLES,m.count,gl.UNSIGNED_INT,0); }
  gl.depthMask(true);
}
let drag=null;
cv.addEventListener('pointerdown', e=>{ drag={x:e.clientX,y:e.clientY,shift:e.shiftKey||e.button===2}; cv.setPointerCapture(e.pointerId); });
cv.addEventListener('pointermove', e=>{ if(!drag) return; const dx=e.clientX-drag.x, dy=e.clientY-drag.y; drag.x=e.clientX; drag.y=e.clientY;
  if (drag.shift){ pan[0]+=dx*dist/900; pan[1]-=dy*dist/900; } else { yaw+=dx*0.008; pitch=Math.max(-1.55,Math.min(1.55,pitch+dy*0.008)); } draw(); });
cv.addEventListener('pointerup', ()=>drag=null); cv.addEventListener('contextmenu', e=>e.preventDefault());
cv.addEventListener('wheel', e=>{ e.preventDefault(); dist=Math.max(80,Math.min(2500,dist*Math.exp(e.deltaY*0.001))); draw(); }, {passive:false});
document.querySelectorAll('#views button').forEach(b=>b.onclick=()=>{ [yaw,pitch]=VIEWS[b.dataset.v]; pan=[0,0]; draw(); });
if (VIEWS[location.hash.slice(1)]) [yaw,pitch]=VIEWS[location.hash.slice(1)];
addEventListener('resize', draw); matchMedia('(prefers-color-scheme: dark)').addEventListener('change', draw);

const hex = c => '#'+c.map(v=>Math.round(v*255).toString(16).padStart(2,'0')).join('');
const layers = document.getElementById('layers');
for (const m of meshes){ const l=document.createElement('label');
  l.innerHTML=`<input type="checkbox" ${m.visible?'checked':''}><span class="sw" style="background:${hex(m.color)}"></span>${m.name}`
    + (m.info.volume_ml ? `<span class="v" style="margin-left:auto;color:var(--muted)">${m.info.volume_ml} ml</span>` : '');
  l.querySelector('input').onchange=e=>{ m.visible=e.target.checked; draw(); }; layers.appendChild(l); }
const cbox = document.getElementById('contacts'), maxp = Math.max(...DATA.classes.map(c=>c.pct));
for (const c of DATA.classes){ const d=document.createElement('div');
  d.innerHTML=`<div class="row"><span class="sw" style="background:${c.color}"></span>${c.name}<span class="v">${c.pct.toFixed(1)}%</span></div>`
   + `<div class="bar" style="width:calc((100% - 20px)*${c.pct/maxp});background:${c.color}"></div>`; cbox.appendChild(d); }
const cut = document.getElementById('cut');
function setCut(){ const t = cut.value/100; clipY = yTop - t*(yTop - yLiverBack) + 0.01;
  document.getElementById('cutv').textContent = t===0 ? 'Closed body.' : `Everything in front of a plane ${Math.round(yTop-clipY)} mm behind the front of the body is hidden (the liver and organs are never cut).`;
  draw(); }
cut.oninput = setCut; setCut();
</script></body></html>
"""
