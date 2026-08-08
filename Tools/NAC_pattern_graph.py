# Copyright (c) 2026 Dmitry Feklin (FeklinDN@gmail.com) GNU General Public License v3.0
#
# Interactive visualizer for NAC Patterns (Level 4/5 outputs).
# Serves an interactive D3.js force-directed graph on http://localhost:5051
#
# Usage:
#   python NAC_pattern_graph.py

import sys
import os
import webbrowser
import threading

try:
    from flask import Flask
except ImportError:
    print("Flask is required. Install with: pip install flask")
    sys.exit(1)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>NAC Pattern Visualizer</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&display=swap');
:root {
  --bg:#08090c; --bg2:#0e1117; --bg3:#161b24; --grid:#171f2e; --border:#1e2d45;
  --text:#c8d8f0; --dim:#3a5070; --cyan:#00e5ff; --w:#f8f8f2;
  --ci:#00ff88; --co:#00e5ff; --cp:#ff8c00; --ck:#6272a4; --cc:#ff3c5a;
  --cl:#bd93f9; --cn:#8be9fd; --ca:#ffb86c; --cat:#ff79c6; --ce:#f1fa8c;
  --car:#5af78e; --cs:#57c7ff; --cr:#ff6ac1; --cx:#4a6080;
}
*{box-sizing:border-box;margin:0;padding:0}
html,body{width:100%;height:100%;overflow:hidden;display:flex}
body{background:var(--bg);color:var(--text);font-family:'IBM Plex Mono',monospace}

/* Grid background for SVG area only */
#right-panel::before{content:'';position:fixed;inset:0;z-index:0;pointer-events:none;
  background-image:linear-gradient(var(--grid) 1px,transparent 1px),
    linear-gradient(90deg,var(--grid) 1px,transparent 1px);
  background-size:40px 40px}

/* ── UI Layout ── */
#left-panel {
  width: 400px; min-width: 300px; max-width: 600px;
  background: var(--bg2); border-right: 1px solid var(--border);
  display: flex; flex-direction: column; z-index: 10; padding: 15px; gap: 15px;
}
#right-panel {
  flex: 1; position: relative; overflow: hidden;
}

.brand{font-size:16px;font-weight:600;color:var(--cyan);letter-spacing:.1em; margin-bottom: 5px;}
.subtitle{font-size: 11px; color: var(--dim);}

textarea {
  flex: 1; resize: none; background: var(--bg); border: 1px solid var(--border);
  color: var(--text); padding: 10px; font-family: 'IBM Plex Mono', monospace;
  font-size: 11px; line-height: 1.5; border-radius: 4px; outline: none;
  white-space: pre;
}
textarea:focus { border-color: var(--cyan); }

.controls { display: flex; flex-direction: column; gap: 10px; }
.btn-row { display: flex; gap: 10px; }

.btn {
  flex: 1; font-family: inherit; font-size: 12px; font-weight: 600; padding: 10px;
  border-radius: 4px; cursor: pointer; border: 1px solid var(--border);
  background: var(--bg3); color: var(--text); transition: all .15s;
}
.btn:hover { border-color: var(--cyan); color: var(--cyan); }
.btn.on { background: #00e5ff20; border-color: var(--cyan); color: var(--cyan); }
.btn:disabled{cursor:not-allowed;color:var(--dim);border-color:var(--border)}

/* ── SVG canvas ── */
#cv{position:absolute;inset:0;z-index:1}
svg{display:block;width:100%;height:100%}

/* ── Edges ── */
.lk{fill:none;stroke:#5a7fb0;stroke-width:1.5;opacity:.65; transition: stroke .2s;}
.lk.inter{stroke:#ff3c5a; stroke-width:2; stroke-dasharray: 4 4;}
.lk:hover {stroke: var(--cyan); stroke-width: 2.5; opacity: 1;}

/* ── Nodes ── */
.nd{cursor:grab;transition:transform .15s}
.nd:active {cursor:grabbing;}
.nd-bg { filter: drop-shadow(0 0 4px rgba(0,0,0,0.8)); transition: stroke-width 0.2s;}
.nd.fixed .nd-bg { stroke-width: 4px !important; filter: drop-shadow(0 0 8px var(--cyan)); }

.tag-label { font-size: 7.5px; fill: var(--cp); font-weight: bold; }
.const-label { font-size: 7px; fill: #a0b0c0; }

/* ── Tooltip ── */
#tt{position:fixed;z-index:200;pointer-events:none;
  background:#08090cf2;border:1px solid var(--border);
  border-radius:4px;padding:10px 14px;max-width:350px;
  font-size:11px;line-height:1.8;backdrop-filter:blur(8px);display:none}
.tt-h{font-weight:600;color:var(--cyan);margin-bottom:5px;font-size:13px}
.tt-r{display:flex;gap:8px}
.tt-k{color:var(--dim);min-width:70px;flex-shrink:0}
.tt-v{color:var(--w);word-break:break-word}

/* ── Legend ── */
#leg{position:absolute;bottom:15px;left:15px;z-index:100;
  background:#090c12cc;border:1px solid var(--border);border-radius:4px;
  padding:10px 14px;backdrop-filter:blur(8px);
  font-size:10px;line-height:1.8;
  display:grid;grid-template-columns:1fr;gap:0}
.li{display:flex;align-items:center;gap:7px;color:var(--dim)}
.ld{width:9px;height:9px;border-radius:50%;flex-shrink:0}
</style>
</head>
<body>

<div id="left-panel">
  <div>
    <div class="brand">NAC // PATTERN VIEWER</div>
    <div class="subtitle">Paste Level 4/5 output to generate DAG</div>
  </div>
  
  <textarea id="txt-input" spellcheck="false" placeholder="Paste miner output here...&#10;&#10;Example:&#10;[11 TIMES] Maximal Repeating Subgraph:&#10;  3 * (layer_norm([768])[1][out1] -> linear -> view([1,-1,12,64]) -> transpose(1,2) -> attention[0]),&#10;  view(1,768)[in2] -> linear -> add[in1] -> layer_norm([768])[0] -> linear -> gelu -> linear -> add[0] -> layer_norm([768])[1][out1],&#10;  attention[0] -> transpose(1,2)[out2],&#10;  layer_norm([768])[0] -> add[0]"></textarea>
  
  <div class="controls">
    <button class="btn" id="btn-render" style="border-color:var(--cyan); color:var(--cyan);">Render Graph</button>
    <div class="btn-row">
      <button class="btn" id="btn-fold" title="Toggle full pattern expansion">Unfold: OFF</button>
      <button class="btn" id="btn-untangle" title="Blast nodes apart to resolve overlaps">Untangle</button>
    </div>
    <div class="btn-row">
      <button class="btn" id="btn-reset" title="Recalculate layout strictly from left to right">Reset Layout</button>
      <button class="btn" id="btn-fit">Fit View</button>
    </div>
  </div>
</div>

<div id="right-panel">
  <div id="cv">
    <svg id="sv">
      <defs>
        <marker id="ar" viewBox="0 0 8 8" refX="8" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L0,8 L8,4 z" fill="#2a4060"/></marker>
        <marker id="ar-inter" viewBox="0 0 8 8" refX="8" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L0,8 L8,4 z" fill="#ff3c5a"/></marker>
      </defs>
      <g id="root"><g id="gl"></g><g id="gn"></g></g>
    </svg>
  </div>
  
  <div id="leg">
    <div class="li"><div class="ld" style="background:var(--cl)"></div>linear/matmul</div>
    <div class="li"><div class="ld" style="background:var(--cn)"></div>norm</div>
    <div class="li"><div class="ld" style="background:var(--ca)"></div>activation</div>
    <div class="li"><div class="ld" style="background:var(--cat)"></div>attention</div>
    <div class="li"><div class="ld" style="background:var(--cs)"></div>shape/view</div>
    <div class="li"><div class="ld" style="background:var(--car)"></div>arithmetic</div>
    <div class="li" style="margin-top: 5px; color:#ff3c5a; font-weight:bold;">- - - inter-block edge</div>
    <div class="li" style="color:#00e5ff; font-weight:bold;">(Double-click node to unpin)</div>
  </div>
</div>

<div id="tt"></div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js"></script>
<script>
// ══════════════════════════════════════════════════════════════════
// Graph Rendering Logic
// ══════════════════════════════════════════════════════════════════
const COL = {
  linear:'#bd93f9', norm:'#8be9fd', act:'#ffb86c', attn:'#ff79c6',
  embed:'#f1fa8c', arith:'#5af78e', shape:'#57c7ff', reduce:'#ff6ac1', other:'#4a6080'
};

const GROUPS = {
  'linear': ['linear', 'mm', 'addmm', 'matmul'],
  'norm':   ['layer_norm', 'batch_norm', 'group_norm'],
  'act':    ['relu', 'gelu', 'silu', 'tanh', 'sigmoid'],
  'attn':   ['attention', 'softmax'],
  'embed':  ['embedding'],
  'arith':  ['add', 'mul', 'sub', 'div', 'pow', 'where'],
  'shape':  ['view', 'reshape', 'permute', 'transpose', 'unsqueeze', 'squeeze', 'slice', 'select', 'cat'],
};

function getGroup(name) {
  for (const [g, ops] of Object.entries(GROUPS)) {
    if (ops.some(o => name.includes(o))) return g;
  }
  return 'other';
}

function getNodeColor(name) {
  return COL[getGroup(name)] || COL.other;
}

let isUnfolded = false;
let currentNodes = [];
let currentEdges = [];
let _sim, _zoom, _svg, _nG, _lk;
let isUntangling = false;

// ── Parser ──
function parseInputText(text) {
    if (!text.trim()) return null;

    let blockCount = 1;
    let match = text.match(/\[(\d+)\s+TIMES\]/i);
    if (match) {
        blockCount = parseInt(match[1]);
    }

    let pathsText = text;
    let headerSplit = text.split(/Subgraph:\s*\n/);
    if (headerSplit.length > 1) {
        pathsText = headerSplit[1];
    } else {
        pathsText = text.replace(/\[\d+\s+TIMES\].*\n/, '');
    }

    let rawPaths = pathsText.split(/,\s*\n/);
    let parsedPaths = [];
    let uidSeq = 0;

    rawPaths.forEach(rp => {
        rp = rp.trim();
        if(!rp) return;
        
        let multiplier = 1;
        let mMatch = rp.match(/^(\d+)\s*\*\s*\((.*)\)$/);
        let innerPathStr = rp;
        if (mMatch) {
            multiplier = parseInt(mMatch[1]);
            innerPathStr = mMatch[2].trim();
        }

        for(let m=0; m<multiplier; m++) {
            let nodeStrs = innerPathStr.split('->').map(s=>s.trim());
            let pathNodes = [];

            nodeStrs.forEach(nStr => {
                let tags = [];
                let nameAndConst = nStr;
                
                while (true) {
                    let lastTagMatch = nameAndConst.match(/\[([^\]]+)\]$/);
                    if (lastTagMatch) {
                        let innerTags = lastTagMatch[1].split(',').map(t => t.trim());
                        tags.unshift(...innerTags);
                        nameAndConst = nameAndConst.slice(0, lastTagMatch.index).trim();
                    } else {
                        break;
                    }
                }

                let consts = "";
                let name = nameAndConst;
                let cMatch = nameAndConst.match(/\((.*)\)$/);
                if (cMatch) {
                    consts = cMatch[0];
                    name = nameAndConst.slice(0, cMatch.index).trim();
                }

                let nodeIndex = null;
                let strTags = [];
                tags.forEach(t => {
                    if (!isNaN(t)) nodeIndex = parseInt(t);
                    else strTags.push(t);
                });

                let blockId;
                if (nodeIndex !== null) {
                    blockId = `${name}_idx${nodeIndex}`; 
                } else {
                    blockId = `uniq_${uidSeq++}_${name}`; 
                }

                pathNodes.push({
                    blockId: blockId,
                    name: name,
                    consts: consts,
                    tags: strTags
                });
            });
            parsedPaths.push(pathNodes);
        }
    });

    return { blockCount, paths: parsedPaths };
}

function buildGraphData(parsed, unfold) {
    let nodes = new Map();
    let edges = [];

    const blocksToRender = unfold ? parsed.blockCount : 1;
    
    // 1. Create blocks
    for (let b = 0; b < blocksToRender; b++) {
        parsed.paths.forEach(path => {
            for (let i = 0; i < path.length; i++) {
                let n = path[i];
                let globalId = `${n.blockId}_b${b}`;
                
                if (!nodes.has(globalId)) {
                    nodes.set(globalId, {
                        id: globalId,
                        blockIndex: b,
                        name: n.name,
                        consts: n.consts,
                        tags: n.tags,
                        group: getGroup(n.name)
                    });
                }
                
                // Intrablock connections
                if (i < path.length - 1) {
                    let nextGlobalId = `${path[i+1].blockId}_b${b}`;
                    edges.push({
                        source: globalId,
                        target: nextGlobalId,
                        type: 'intra'
                    });
                }
            }
        });
    }

    // 2. Inter-block connections (outX -> inX)
    if (unfold && blocksToRender > 1) {
        for (let b = 0; b < blocksToRender - 1; b++) {
            let outNodes = [];
            let inNodes = [];
            
            nodes.forEach(v => {
                if (v.blockIndex === b) {
                    v.tags.forEach(t => { if(t.startsWith('out') || t.startsWith('train')) outNodes.push({id: v.id, tag: t}); });
                }
                if (v.blockIndex === b + 1) {
                    v.tags.forEach(t => { if(t.startsWith('in') || t.startsWith('train')) inNodes.push({id: v.id, tag: t}); });
                }
            });

            outNodes.forEach(on => {
                // Determine suffix: handles 'out1' -> '1', 'train2' -> '2'
                let isTrain = on.tag.startsWith('train');
                let suffix = on.tag.replace(/out|train/, '');
                
                // For train tags, out and in tags are identical ('train1' -> 'train1')
                let targetTag = isTrain ? on.tag : `in${suffix}`;
                
                let targetIn = inNodes.find(inN => inN.tag === targetTag);
                if (targetIn) {
                    edges.push({
                        source: on.id,
                        target: targetIn.id,
                        type: 'inter'
                    });
                }
            });
        }
    }

    return { nodes: Array.from(nodes.values()), edges: edges };
}

// ── Layout Algorithm (Left-to-Right DAG) ──
function computeDAGLayout(nodes, edges, width, height) {
    let adj = new Map(nodes.map(n => [n.id, []]));
    let inDeg = new Map(nodes.map(n => [n.id, 0]));
    
    edges.forEach(e => {
        let s = typeof e.source === 'object' ? e.source.id : e.source;
        let t = typeof e.target === 'object' ? e.target.id : e.target;
        adj.get(s).push(t);
        inDeg.set(t, inDeg.get(t) + 1);
    });

    let rank = new Map(nodes.map(n => [n.id, 0]));
    let q = nodes.filter(n => inDeg.get(n.id) === 0).map(n => n.id);
    
    while(q.length > 0) {
        let u = q.shift();
        adj.get(u).forEach(v => {
            rank.set(v, Math.max(rank.get(v), rank.get(u) + 1));
            inDeg.set(v, inDeg.get(v) - 1);
            if (inDeg.get(v) === 0) q.push(v);
        });
    }

    let maxRank = Math.max(...Array.from(rank.values()), 1);
    let rankGroups = new Map();
    nodes.forEach(n => {
        let r = rank.get(n.id) || 0;
        if (!rankGroups.has(r)) rankGroups.set(r, []);
        rankGroups.get(r).push(n);
    });

    const PADDING_X = 60;
    const PADDING_Y = 60;
    const availW = Math.max(width, maxRank * 100) - PADDING_X * 2;
    const availH = height - PADDING_Y * 2;

    nodes.forEach(n => {
        let r = rank.get(n.id) || 0;
        let group = rankGroups.get(r);
        let idx = group.indexOf(n);
        
        n.x = PADDING_X + (r / maxRank) * availW;
        let yFrac = group.length > 1 ? (idx / (group.length - 1)) : 0.5;
        n.y = PADDING_Y + yFrac * availH;
        
        n.x += (Math.random() - 0.5) * 10;
        n.y += (Math.random() - 0.5) * 10;
    });
}

function drawGraph(data) {
    const svg = d3.select('#sv');
    const W = svg.node().clientWidth;
    const H = svg.node().clientHeight;

    if (!_zoom) {
        _zoom = d3.zoom().scaleExtent([0.05, 4]).on('zoom', e => d3.select('#root').attr('transform', e.transform));
        svg.call(_zoom).on('dblclick.zoom', null);
        _svg = svg;
    }

    if (_sim) _sim.stop();
    d3.select('#gl').selectAll('*').remove();
    d3.select('#gn').selectAll('*').remove();

    currentNodes = data.nodes;
    currentEdges = data.edges;

    computeDAGLayout(currentNodes, currentEdges, W, H);

    // ИСПРАВЛЕННАЯ ФИЗИКА:
    // Гравитация X/Y сделана очень слабой (0.05), чтобы узлы могли органично распутываться.
    // Если пользователь перетащит узел - он там и останется (d.fx/d.fy).
    _sim = d3.forceSimulation(currentNodes)
        .force('link', d3.forceLink(currentEdges).id(d => d.id).distance(d => d.type === 'inter' ? 120 : 45).strength(1.0))
        .force('charge', d3.forceManyBody().strength(-200)) // Сильное отталкивание
        .force('collide', d3.forceCollide(30).strength(0.8))
        .force('x', d3.forceX(n => n.x).strength(0.05))  // Слабая гравитация X
        .force('y', d3.forceY(n => n.y).strength(0.05))  // Слабая гравитация Y
        .alphaDecay(0.02)
        .velocityDecay(0.45);

    _lk = d3.select('#gl').selectAll('path').data(currentEdges).join('path')
        .attr('class', d => d.type === 'inter' ? 'lk inter' : 'lk')
        .attr('marker-end', d => d.type === 'inter' ? 'url(#ar-inter)' : 'url(#ar)');

    _nG = d3.select('#gn').selectAll('g').data(currentNodes, d => d.id).join('g')
        .attr('class', 'nd')
        .call(d3.drag()
            .on('start', (ev, d) => { 
                if (!ev.active) _sim.alphaTarget(0.15).restart(); 
                d.fx = d.x; d.fy = d.y; 
            })
            .on('drag', (ev, d) => { 
                d.fx = ev.x; d.fy = ev.y; 
            })
            .on('end', (ev, d) => { 
                if (!ev.active) _sim.alphaTarget(0); 
                // ВАЖНО: d.fx и d.fy НЕ сбрасываются. Узел остается ПРИКОЛОТЫМ!
                d3.select(this).classed('fixed', true);
            })
        )
        // ДВОЙНОЙ КЛИК ДЛЯ ОТКРЕПЛЕНИЯ
        .on('dblclick', function(ev, d) {
            d.fx = null;
            d.fy = null;
            d3.select(this).classed('fixed', false);
            _sim.alpha(0.2).restart();
        })
        .on('mouseover', showTT)
        .on('mousemove', moveTT)
        .on('mouseout', hideTT);

    _nG.each(function(d) {
        const g = d3.select(this);
        const c = getNodeColor(d.name);
        
        g.append('circle').attr('r', 16)
         .attr('class', 'nd-bg')
         .style('fill', '#0b0f18')
         .style('stroke', c)
         .style('stroke-width', 2);
         
        let shortName = d.name.split('_')[0]; 
        if (shortName.length > 6) shortName = shortName.slice(0,5) + '…';
        g.append('text').attr('text-anchor', 'middle').attr('y', 3)
         .attr('font-size', 8).style('fill', '#fff').text(shortName);

        if (d.tags.length > 0) {
            g.append('text').attr('class', 'tag-label')
             .attr('text-anchor', 'middle').attr('y', -20)
             .text('[' + d.tags.join(',') + ']');
        }
        
        if (d.consts) {
            let cStr = d.consts;
            if (cStr.length > 15) cStr = cStr.slice(0,13) + '…)';
            g.append('text').attr('class', 'const-label')
             .attr('text-anchor', 'middle').attr('y', 24)
             .text(cStr);
        }
    });

    _sim.on('tick', () => {
        _lk.attr('d', d => {
            const sx=d.source.x, sy=d.source.y, tx=d.target.x, ty=d.target.y;
            const dx=tx-sx, dy=ty-sy, len=Math.sqrt(dx*dx+dy*dy)||1;
            const R = 18;
            if(len < R*2) return '';
            const sx2=sx+(dx/len)*R, sy2=sy+(dy/len)*R;
            const ex=tx-(dx/len)*R, ey=ty-(dy/len)*R;
            return `M${sx2},${sy2} L${ex},${ey}`;
        });
        _nG.attr('transform', d => `translate(${d.x},${d.y})`);
        // Обновляем визуальный класс для закрепленных узлов
        _nG.classed('fixed', d => d.fx !== null && d.fy !== null);
    });

    setTimeout(fitView, 600);
}

// ── Tooltip ──
const _tt = document.getElementById('tt');
function showTT(ev, d) {
    const r = (k, v) => `<div class="tt-r"><span class="tt-k">${k}</span><span class="tt-v">${v}</span></div>`;
    let h = `<div class="tt-h">${d.name}</div>`;
    h += r('Block Index', d.blockIndex);
    if(d.consts) h += r('Constants', d.consts);
    if(d.tags.length) h += r('Tags', `[${d.tags.join(', ')}]`);
    h += r('Group', d.group);
    
    _tt.innerHTML = h;
    _tt.style.display = 'block';
    moveTT(ev);
}
function moveTT(ev) {
    let x = ev.clientX + 15, y = ev.clientY + 15;
    if(x + 350 > window.innerWidth) x = ev.clientX - 350 - 15;
    _tt.style.left = x + 'px'; _tt.style.top = y + 'px';
}
function hideTT() { _tt.style.display = 'none'; }

function fitView() {
    if(!_svg || !_zoom || !currentNodes.length) return;
    const xs = currentNodes.map(n => n.x), ys = currentNodes.map(n => n.y);
    const x0 = Math.min(...xs)-60, x1 = Math.max(...xs)+60;
    const y0 = Math.min(...ys)-60, y1 = Math.max(...ys)+60;
    const W = _svg.node().clientWidth, H = _svg.node().clientHeight;
    const sc = Math.min(1.5, 0.9 * Math.min(W/(x1-x0), H/(y1-y0)));
    const tx = W/2 - sc*(x0+x1)/2, ty = H/2 - sc*(y0+y1)/2;
    _svg.transition().duration(700).call(_zoom.transform, d3.zoomIdentity.translate(tx,ty).scale(sc));
}

function untangleGraph() {
    if (!_sim || isUntangling) return;
    isUntangling = true;
    const btn = document.getElementById('btn-untangle');
    btn.disabled = true;
    
    // Сбрасываем все ручные фиксации узлов
    currentNodes.forEach(n => { n.fx = null; n.fy = null; });
    _nG.classed('fixed', false);
    
    // Выключаем гравитацию к центру, включаем взрывное отталкивание
    const chargeForce = _sim.force('charge');
    const xForce = _sim.force('x');
    const yForce = _sim.force('y');
    
    const origCharge = chargeForce ? chargeForce.strength() : -200;
    
    if (chargeForce) chargeForce.strength(-1000);
    if (xForce) xForce.strength(0);
    if (yForce) yForce.strength(0);
    
    _sim.alpha(0.9).restart();
    
    setTimeout(() => {
        // Возвращаем нормальную физику
        if (chargeForce) chargeForce.strength(origCharge);
        if (xForce) xForce.strength(0.05);
        if (yForce) yForce.strength(0.05);
        _sim.alpha(0.3).restart();
        isUntangling = false;
        btn.disabled = false;
    }, 1500);
}

// ── Actions ──
document.getElementById('btn-render').addEventListener('click', () => {
    const txt = document.getElementById('txt-input').value;
    const parsed = parseInputText(txt);
    if (parsed) {
        if (parsed.blockCount > 24) {
            isUnfolded = false;
            const btn = document.getElementById('btn-fold');
            btn.textContent = 'Unfold: OFF';
            btn.classList.remove('on');
        }
        const data = buildGraphData(parsed, isUnfolded);
        drawGraph(data);
    }
});

document.getElementById('btn-fold').addEventListener('click', function() {
    isUnfolded = !isUnfolded;
    this.textContent = isUnfolded ? 'Unfold: ON' : 'Unfold: OFF';
    this.classList.toggle('on', isUnfolded);
    
    const txt = document.getElementById('txt-input').value;
    const parsed = parseInputText(txt);
    if (parsed) {
        const data = buildGraphData(parsed, isUnfolded);
        drawGraph(data);
    }
});

document.getElementById('btn-reset').addEventListener('click', () => {
    if (!_sim || !currentNodes.length) return;
    
    // Сбрасываем закрепления
    currentNodes.forEach(n => { n.fx = null; n.fy = null; });
    _nG.classed('fixed', false);
    
    // Пересчитываем идеальную сетку слева направо
    computeDAGLayout(currentNodes, currentEdges, _svg.node().clientWidth, _svg.node().clientHeight);
    
    // Жестко притягиваем узлы к сетке на короткое время
    _sim.force('x', d3.forceX(n => n.x).strength(0.3));
    _sim.force('y', d3.forceY(n => n.y).strength(0.3));
    _sim.alpha(0.8).restart();
    
    setTimeout(() => {
        // Ослабляем гравитацию для органичности
        _sim.force('x', d3.forceX(n => n.x).strength(0.05));
        _sim.force('y', d3.forceY(n => n.y).strength(0.05));
        fitView();
    }, 800);
});

document.getElementById('btn-untangle').addEventListener('click', untangleGraph);
document.getElementById('btn-fit').addEventListener('click', fitView);

// Стартовый рендер
drawGraph({nodes: [], edges: []});

</script>
</body>
</html>"""


def create_app():
    app = Flask(__name__)
    @app.route('/')
    def index():
        return HTML_PAGE, 200, {'Content-Type': 'text/html; charset=utf-8'}
    return app

def main():
    port = 5051
    host = '127.0.0.1'
    url = f"http://{host}:{port}"
    app = create_app()

    threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    print(f"\n  NAC Pattern Graph Visualizer")
    print(f"  Open: {url}")
    print(f"  Press Ctrl+C to stop.\n")

    import logging
    log = logging.getLogger('werkzeug')
    log.setLevel(logging.ERROR)
    app.run(host=host, port=port, debug=False, use_reloader=False)

if __name__ == '__main__':
    main()
