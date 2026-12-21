#!/usr/bin/env python3
"""Atelier Deck Studio — Live Multi-Media PPTX, Video, Chart & Drag-and-Drop Chrome Workbench.

Provides a warm-editorial 1920x993 browser workbench backed by a real local HTTP API so an
autonomous computer-use + terminal coding agent can:
  1. Stream live terminal / coding / ffmpeg / python-pptx / LibreOffice output on screen.
  2. Preview & scrub real trimmed MP4 videos and high-DPI generated PNG charts.
  3. Visually DRAG AND DROP real images, charts, and video clips from the Media Drawer
     onto 16:9 slide drop zones AND drag slide cards to reorder the 10-slide storyboard
     (using smooth pointer mousedown/mousemove/mouseup events with visible drag ghosts).
  4. Visually inspect EVERY real LibreOffice-rendered .pptx slide (Slides 1..10) in the
     Visual QA gallery, log layout critiques, re-build V2 FINAL, and approve 10/10 slides.
"""
import http.server
import json
import mimetypes
import threading
import time
from pathlib import Path
from urllib.parse import urlparse


STUDIO_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Atelier Deck Studio — Multi-Media Keynote, Video & Drag-and-Drop Workbench</title>
<style>
  * { box-sizing: border-box; user-select: none; }
  html, body {
    margin: 0; padding: 0; width: 1920px; height: 993px; overflow: hidden;
    background: #F4EDE1; color: #241C16;
    font-family: "Avenir Next", -apple-system, BlinkMacSystemFont, sans-serif;
  }
  .app { display: flex; flex-direction: column; width: 1920px; height: 993px; }
  .topbar {
    height: 58px; background: #1E1813; color: #FAF3E6;
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 24px; border-bottom: 2px solid #C85A36;
  }
  .brand { display: flex; align-items: center; gap: 14px; }
  .brand h1 { margin: 0; font-size: 19px; font-weight: 700; letter-spacing: 0.02em; }
  .pill {
    font-size: 11.5px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
    padding: 4px 12px; border-radius: 999px; background: #C85A36; color: #FAF3E6;
  }
  .pill.ok { background: #4F7748; }
  .tabs { display: flex; gap: 8px; }
  .tab {
    background: #2E2620; color: #D7C8B5; border: 1px solid #44382E;
    padding: 7px 16px; border-radius: 8px; font-size: 13px; font-weight: 600;
    cursor: pointer; transition: all 0.12s;
  }
  .tab:hover { background: #3A3028; color: #FAF3E6; }
  .tab.active { background: #FAF3E6; color: #1E1813; border-color: #FAF3E6; }
  .kpis-mini { display: flex; gap: 16px; font-size: 12.5px; color: #D8C7B2; }
  .kpis-mini b { color: #E8B14A; }

  .main { flex: 1; display: flex; min-height: 0; position: relative; }
  .view { display: none; width: 100%; height: 100%; padding: 18px 22px; gap: 18px; }
  .view.active { display: flex; }

  /* Terminal & Pipeline View */
  .term-left { flex: 1.35; display: flex; flex-direction: column; background: #1B1612; color: #F2E7D5; border-radius: 14px; border: 1px solid #352B23; overflow: hidden; }
  .panel-hdr {
    height: 42px; padding: 0 16px; display: flex; align-items: center; justify-content: space-between;
    background: #EFE6D7; border-bottom: 1px solid #DDD0BC; font-size: 13px; font-weight: 700; color: #4A3A2E;
    text-transform: uppercase; letter-spacing: 0.05em;
  }
  .term-left .panel-hdr { background: #261F1A; border-bottom-color: #382E26; color: #D9C6AE; }
  .term-body {
    flex: 1; padding: 14px 18px; overflow-y: auto;
    font-family: "SF Mono", Menlo, monospace; font-size: 12.5px; line-height: 1.5;
    white-space: pre-wrap; word-break: break-word;
  }
  .term-cmd { color: #E8B14A; font-weight: 700; margin-top: 8px; }
  .term-ok { color: #84B878; }
  .term-err { color: #E26B4B; }
  .term-right { flex: 0.9; display: flex; flex-direction: column; gap: 14px; }
  .card {
    background: #FAF5EC; border: 1px solid #DFD2BE; border-radius: 14px; overflow: hidden;
    display: flex; flex-direction: column;
  }
  .checklist { padding: 12px 16px; display: flex; flex-direction: column; gap: 8px; font-size: 13.5px; }
  .chk { display: flex; align-items: center; justify-content: space-between; padding: 8px 11px; border-radius: 8px; background: #F2E9DA; border: 1px solid #E3D6C2; }
  .chk.done { background: #E9F1E6; border-color: #B9CFAF; color: #264221; font-weight: 600; }

  /* Media Lab View */
  .media-grid-wrap { flex: 1.25; display: flex; flex-direction: column; background: #FAF5EC; border: 1px solid #DFD2BE; border-radius: 14px; overflow: hidden; }
  .media-grid {
    flex: 1; padding: 14px; overflow-y: auto;
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; align-content: start;
  }
  .mcard {
    background: #F4ECDF; border: 2px solid #DDD0BC; border-radius: 10px; padding: 8px;
    cursor: pointer; display: flex; flex-direction: column; gap: 6px; transition: border-color 0.12s;
  }
  .mcard:hover, .mcard.selected { border-color: #C85A36; background: #FBF6EE; }
  .mcard img, .mcard video { width: 100%; height: 132px; object-fit: cover; border-radius: 6px; background: #1F1914; display: block; }
  .mcard .mname { font-size: 12.5px; font-weight: 700; color: #2D221A; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .mcard .mmeta { font-size: 11px; color: #7C6B5A; }
  .media-preview { flex: 0.95; display: flex; flex-direction: column; background: #FAF5EC; border: 1px solid #DFD2BE; border-radius: 14px; overflow: hidden; }
  .preview-stage { flex: 1; padding: 16px; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 12px; background: #EFE6D7; }
  .preview-stage img, .preview-stage video { max-width: 100%; max-height: 540px; border-radius: 10px; box-shadow: 0 10px 28px rgba(34,26,20,0.18); background: #1C1612; }
  .video-ctrls { display: flex; gap: 10px; align-items: center; }
  .btn {
    background: #2A211A; color: #FAF3E6; border: 0; border-radius: 8px;
    padding: 8px 16px; font-size: 13px; font-weight: 600; cursor: pointer;
  }
  .btn.terra { background: #C85A36; }
  .btn.olive { background: #4F7748; }
  .btn.ghost { background: #E7DCC9; color: #2A211A; }

  /* Slide Composer Drag & Drop View */
  .comp-drawer { width: 340px; display: flex; flex-direction: column; background: #FAF5EC; border: 1px solid #DFD2BE; border-radius: 14px; overflow: hidden; }
  .drawer-list { flex: 1; overflow-y: auto; padding: 10px; display: flex; flex-direction: column; gap: 9px; }
  .drag-asset {
    display: flex; align-items: center; gap: 10px; padding: 8px;
    background: #F2E9DA; border: 2px solid #DDD0BC; border-radius: 10px;
    cursor: grab; transition: border-color 0.12s, transform 0.1s;
  }
  .drag-asset:hover { border-color: #C85A36; }
  .drag-asset img { width: 84px; height: 50px; object-fit: cover; border-radius: 5px; background: #1E1813; flex-shrink: 0; pointer-events: none; }
  .drag-asset .info { flex: 1; min-width: 0; pointer-events: none; }
  .drag-asset .t { font-size: 12.5px; font-weight: 700; color: #281E17; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .drag-asset .s { font-size: 11px; color: #7C6B5A; margin-top: 2px; }

  .comp-center { flex: 1; display: flex; flex-direction: column; gap: 12px; }
  .slide-canvas {
    flex: 1; background: #FAF3E6; border: 2px solid #D5C5AC; border-radius: 14px;
    box-shadow: 0 14px 36px rgba(34,26,20,0.12);
    padding: 26px 32px; display: flex; flex-direction: column; gap: 16px; position: relative;
  }
  .slide-canvas.dark { background: #1F1914; color: #FAF3E6; border-color: #463A30; }
  .slide-top-meta { display: flex; justify-content: space-between; align-items: center; font-size: 12px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #C85A36; }
  .slide-title-in {
    font-family: Georgia, Baskerville, serif; font-size: 32px; font-weight: 700;
    background: transparent; border: 1px dashed transparent; color: inherit; width: 100%; padding: 4px 6px; border-radius: 6px;
  }
  .slide-title-in:focus { outline: none; border-color: #C85A36; background: rgba(200,90,54,0.08); }
  .slide-body-grid { flex: 1; display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 20px; min-height: 0; }
  .drop-zone {
    border: 2.5px dashed #C4B299; border-radius: 12px; background: rgba(235, 224, 206, 0.45);
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    padding: 12px; position: relative; overflow: hidden; transition: all 0.14s;
  }
  .slide-canvas.dark .drop-zone { background: rgba(255,245,230,0.06); border-color: #5E4E40; }
  .drop-zone.hover { border-color: #C85A36; background: rgba(200,90,54,0.16); transform: scale(1.01); }
  .drop-zone.filled { border-style: solid; border-color: #5B7553; }
  .drop-zone img, .drop-zone video { max-width: 100%; max-height: 360px; object-fit: contain; border-radius: 8px; pointer-events: none; }
  .drop-hint { font-size: 14px; font-weight: 700; color: #8A7560; text-align: center; pointer-events: none; }
  .drop-cap { font-size: 12px; font-weight: 700; color: #4F7748; margin-top: 8px; pointer-events: none; }
  .slide-canvas.dark .drop-cap { color: #E8B14A; }
  .notes-box { display: flex; flex-direction: column; gap: 10px; }
  .bullet-area {
    flex: 1; padding: 12px 14px; border-radius: 10px; border: 1px solid #D9CBB6;
    background: rgba(255,252,246,0.75); color: #241C16; font-size: 14.5px; line-height: 1.55; resize: none;
    font-family: "Avenir Next", sans-serif;
  }
  .slide-canvas.dark .bullet-area { background: #2A221C; color: #F5ECD9; border-color: #463A30; }

  .comp-rail { width: 320px; display: flex; flex-direction: column; background: #FAF5EC; border: 1px solid #DFD2BE; border-radius: 14px; overflow: hidden; }
  .rail-list { flex: 1; overflow-y: auto; padding: 10px; display: flex; flex-direction: column; gap: 7px; }
  .s-item {
    padding: 9px 11px; border-radius: 9px; background: #F2E9DA; border: 2px solid #E0D3BF;
    cursor: grab; display: flex; align-items: center; gap: 10px; transition: all 0.12s;
  }
  .s-item.active { border-color: #C85A36; background: #FFF8EE; }
  .s-item.drop-target { border-color: #4F7748; background: #E9F2E6; }
  .s-num {
    width: 26px; height: 26px; border-radius: 6px; background: #2A211A; color: #FAF3E6;
    display: flex; align-items: center; justify-content: center; font-size: 12px; font-weight: 700; flex-shrink: 0;
  }
  .s-info { flex: 1; min-width: 0; pointer-events: none; }
  .s-info .st { font-size: 12.5px; font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .s-info .sm { font-size: 11px; color: #7C6B5A; }

  /* Visual QA View (Real LibreOffice-Rendered PPTX Slides) */
  .qa-left { width: 310px; display: flex; flex-direction: column; background: #FAF5EC; border: 1px solid #DFD2BE; border-radius: 14px; overflow: hidden; }
  .qa-thumbs { flex: 1; overflow-y: auto; padding: 10px; display: flex; flex-direction: column; gap: 8px; }
  .qthumb {
    display: flex; align-items: center; gap: 10px; padding: 7px 9px; border-radius: 9px;
    background: #F2E9DA; border: 2px solid #DFD2BE; cursor: pointer;
  }
  .qthumb.active { border-color: #C85A36; background: #FFF9F0; }
  .qthumb.ok { border-color: #4F7748; }
  .qthumb img { width: 92px; height: 52px; object-fit: cover; border-radius: 4px; background: #1E1813; }
  .qa-main { flex: 1; display: flex; flex-direction: column; background: #FAF5EC; border: 1px solid #DFD2BE; border-radius: 14px; overflow: hidden; }
  .qa-canvas { flex: 1; background: #261F1A; display: flex; align-items: center; justify-content: center; padding: 18px; position: relative; }
  .qa-canvas img { max-width: 100%; max-height: 700px; border-radius: 8px; box-shadow: 0 18px 44px rgba(0,0,0,0.45); }
  .qa-bar { padding: 12px 18px; background: #EFE6D7; border-top: 1px solid #DDD0BC; display: flex; align-items: center; justify-content: space-between; gap: 12px; }

  /* Floating Drag Ghost */
  #drag-ghost {
    position: fixed; pointer-events: none; z-index: 9999; display: none;
    background: #1E1813; color: #FAF3E6; border: 2px solid #E8B14A; border-radius: 10px;
    padding: 8px 12px; box-shadow: 0 16px 36px rgba(0,0,0,0.4);
    font-size: 13px; font-weight: 700; transform: translate(-50%, -50%);
  }
</style>
</head>
<body>
<div class="app">
  <div class="topbar">
    <div class="brand">
      <h1>Atelier Deck Studio</h1>
      <span id="phase-pill" class="pill">STAGE 1 · MEDIA &amp; TERMINAL PIPELINE</span>
    </div>
    <div class="tabs">
      <button id="tab-terminal" class="tab active" onclick="switchTab('terminal')">1. Terminal &amp; Agent</button>
      <button id="tab-media" class="tab" onclick="switchTab('media')">2. Media Lab (Video &amp; Charts)</button>
      <button id="tab-composer" class="tab" onclick="switchTab('composer')">3. Slide Composer (Drag &amp; Drop)</button>
      <button id="tab-qa" class="tab" onclick="switchTab('qa')">4. PPTX Visual QA (LibreOffice)</button>
    </div>
    <div class="kpis-mini">
      <span>Assets: <b id="k-assets">0</b></span>
      <span>Drags: <b id="k-drags">0</b></span>
      <span>QA Approved: <b id="k-qa">0/10</b></span>
    </div>
  </div>

  <div class="main">
    <!-- TAB 1: TERMINAL -->
    <div id="view-terminal" class="view active">
      <div class="term-left">
        <div class="panel-hdr"><span>Live Shell &amp; Coding Agent Output (ffmpeg · matplotlib · python-pptx · LibreOffice)</span><span id="term-status">READY</span></div>
        <div id="term-body" class="term-body">Atelier Deck Studio initialized. Waiting for autonomous agent commands...</div>
      </div>
      <div class="term-right">
        <div class="card" style="flex:1">
          <div class="panel-hdr"><span>Production Pipeline Gates</span><span id="gate-cnt">0/6</span></div>
          <div id="gate-list" class="checklist"></div>
        </div>
        <div class="card" style="flex:0.85">
          <div class="panel-hdr"><span>Deliverables on Disk</span><span id="deliv-cnt">0 files</span></div>
          <div id="deliv-list" class="checklist"></div>
        </div>
      </div>
    </div>

    <!-- TAB 2: MEDIA LAB -->
    <div id="view-media" class="view">
      <div class="media-grid-wrap">
        <div class="panel-hdr"><span>Processed Video Clips, Hero Stills &amp; Data Charts</span><span id="media-cnt">0 items</span></div>
        <div id="media-grid" class="media-grid"></div>
      </div>
      <div class="media-preview">
        <div class="panel-hdr"><span id="prev-title">Media Inspector</span><span id="prev-type">—</span></div>
        <div id="preview-stage" class="preview-stage"><div class="drop-hint">Click any video clip or chart to inspect</div></div>
      </div>
    </div>

    <!-- TAB 3: SLIDE COMPOSER (DRAG & DROP) -->
    <div id="view-composer" class="view">
      <div class="comp-drawer">
        <div class="panel-hdr"><span>Drag Assets → Slide</span><span id="drawer-cnt">0</span></div>
        <div id="drawer-list" class="drawer-list"></div>
      </div>
      <div class="comp-center">
        <div id="slide-canvas" class="slide-canvas">
          <div class="slide-top-meta">
            <span id="c-slide-tag">SLIDE 1 / 10</span>
            <span id="c-slide-layout">HERO + MEDIA</span>
          </div>
          <input id="c-title" class="slide-title-in" value="" oninput="updateSlideField('title', this.value)">
          <div class="slide-body-grid">
            <div id="drop-primary" class="drop-zone" data-slot="primary_media">
              <div class="drop-hint">DROP PRIMARY CHART / IMAGE / VIDEO HERE</div>
            </div>
            <div class="notes-box">
              <div id="drop-secondary" class="drop-zone" data-slot="secondary_media" style="flex:0.95">
                <div class="drop-hint">DROP SECONDARY VISUAL / VIDEO CLIP</div>
              </div>
              <textarea id="c-bullets" class="bullet-area" oninput="updateSlideField('bullets', this.value)"></textarea>
            </div>
          </div>
        </div>
      </div>
      <div class="comp-rail">
        <div class="panel-hdr"><span>10-Slide Deck (Drag to Reorder)</span><span id="reorder-cnt">0 moves</span></div>
        <div id="rail-list" class="rail-list"></div>
      </div>
    </div>

    <!-- TAB 4: VISUAL QA -->
    <div id="view-qa" class="view">
      <div class="qa-left">
        <div class="panel-hdr"><span>Rendered PPTX Slides</span><span id="qa-ver-lbl">V1</span></div>
        <div id="qa-thumbs" class="qa-thumbs"></div>
      </div>
      <div class="qa-main">
        <div class="panel-hdr"><span id="qa-slide-hdr">Slide 1 / 10 — LibreOffice Render</span><span id="qa-status-lbl">PENDING</span></div>
        <div class="qa-canvas"><img id="qa-img" src="" alt="Rendered PPTX slide"></div>
        <div class="qa-bar">
          <div style="display:flex;gap:8px">
            <button id="btn-qa-prev" class="btn ghost" onclick="qaStep(-1)">← Prev Slide</button>
            <button id="btn-qa-next" class="btn ghost" onclick="qaStep(1)">Next Slide →</button>
          </div>
          <div id="qa-note" style="font-size:13px;color:#524134;flex:1;text-align:center">Inspect rendered PPTX slide layout, spacing &amp; typography</div>
          <div style="display:flex;gap:8px">
            <button id="btn-qa-flag" class="btn terra" onclick="qaMark('needs_fix')">Flag Layout Defect</button>
            <button id="btn-qa-ok" class="btn olive" onclick="qaMark('approved')">✓ Approve Slide</button>
          </div>
        </div>
      </div>
    </div>
  </div>
</div>
<div id="drag-ghost"></div>

<script>
let STATE = {
  tab: 'terminal',
  phase: 'STAGE 1 · MEDIA & TERMINAL PIPELINE',
  assets: [],
  slides: [],
  selectedSlideIdx: 0,
  selectedAssetId: null,
  dragsCompleted: 0,
  reordersCompleted: 0,
  videosPreviewed: [],
  qaVersion: 'v1',
  qaSlides: [],
  qaIdx: 0,
  qaMarks: {},
  gates: {},
  deliverables: [],
};

let DRAG = null; // { kind: 'asset'|'slide', assetId?, slideIdx?, label }

function switchTab(name) {
  STATE.tab = name;
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  document.getElementById('view-' + name).classList.add('active');
  renderAll();
}

async function syncFromServer() {
  const res = await fetch('/api/state');
  const data = await res.json();
  STATE.assets = data.assets || [];
  STATE.slides = data.slides || [];
  STATE.qaVersion = data.qa_version || 'v1';
  STATE.qaSlides = data.qa_slides || [];
  STATE.gates = data.gates || {};
  STATE.deliverables = data.deliverables || [];
  if (data.phase) {
    STATE.phase = data.phase;
    const p = document.getElementById('phase-pill');
    p.textContent = data.phase;
    p.className = data.phase.includes('COMPLETE') ? 'pill ok' : 'pill';
  }
  renderAll();
}

async function postAction(endpoint, payload) {
  await fetch(endpoint, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload),
  });
}

window.__appendTerminal = (cmd, output, ok=true) => {
  const el = document.getElementById('term-body');
  const d1 = document.createElement('div');
  d1.className = 'term-cmd';
  d1.textContent = '$ ' + cmd;
  el.appendChild(d1);
  if (output) {
    const d2 = document.createElement('div');
    d2.className = ok ? 'term-ok' : 'term-err';
    d2.textContent = output;
    el.appendChild(d2);
  }
  el.scrollTop = el.scrollHeight;
  document.getElementById('term-status').textContent = ok ? 'EXIT 0' : 'ERR';
};

window.__refreshState = syncFromServer;
window.__switchTab = switchTab;
window.__studioAudit = () => ({
  tab: STATE.tab,
  assets_count: STATE.assets.length,
  slides_count: STATE.slides.length,
  drags_completed: STATE.dragsCompleted,
  reorders_completed: STATE.reordersCompleted,
  videos_previewed: STATE.videosPreviewed.length,
  qa_version: STATE.qaVersion,
  qa_slides_count: STATE.qaSlides.length,
  qa_approved_count: Object.values(STATE.qaMarks).filter(v => v === 'approved').length,
  qa_flagged_count: Object.values(STATE.qaMarks).filter(v => v === 'needs_fix').length,
  slides_with_media: STATE.slides.filter(s => s.primary_media).length,
  slide_order: STATE.slides.map(s => s.id),
});

function renderAll() {
  document.getElementById('k-assets').textContent = String(STATE.assets.length);
  document.getElementById('k-drags').textContent = String(STATE.dragsCompleted + STATE.reordersCompleted);
  const appCnt = Object.values(STATE.qaMarks).filter(v => v === 'approved').length;
  document.getElementById('k-qa').textContent = `${appCnt}/${STATE.qaSlides.length || 10}`;

  // Gates & deliverables
  const gl = document.getElementById('gate-list');
  const gkeys = Object.keys(STATE.gates);
  let gdone = 0;
  gl.innerHTML = gkeys.map(k => {
    const v = STATE.gates[k];
    if (v) gdone++;
    return `<div class="chk ${v ? 'done' : ''}"><span>${k}</span><span>${v ? '✓ PASS' : '…'}</span></div>`;
  }).join('');
  document.getElementById('gate-cnt').textContent = `${gdone}/${gkeys.length}`;

  const dl = document.getElementById('deliv-list');
  dl.innerHTML = STATE.deliverables.map(d =>
    `<div class="chk done"><span>${d.name}</span><span>${d.size}</span></div>`
  ).join('') || '<div class="chk"><span>No exported deliverables yet</span><span>—</span></div>';
  document.getElementById('deliv-cnt').textContent = `${STATE.deliverables.length} files`;

  // Media grid
  document.getElementById('media-cnt').textContent = `${STATE.assets.length} items`;
  const mg = document.getElementById('media-grid');
  mg.innerHTML = STATE.assets.map(a => {
    const sel = a.id === STATE.selectedAssetId ? 'selected' : '';
    const thumb = a.kind === 'video'
      ? `<video src="${a.url}" muted loop playsinline></video>`
      : `<img src="${a.url}?t=${Date.now()%10000}" alt="${a.label}">`;
    return `<div class="mcard ${sel}" onclick="selectMedia('${a.id}')">${thumb}<div class="mname">${a.label}</div><div class="mmeta">${a.kind.toUpperCase()} · ${a.meta || ''}</div></div>`;
  }).join('');

  // Composer Drawer
  document.getElementById('drawer-cnt').textContent = String(STATE.assets.length);
  const dr = document.getElementById('drawer-list');
  dr.innerHTML = STATE.assets.map(a => {
    const turl = a.poster || a.url;
    return `<div class="drag-asset" data-asset-id="${a.id}" data-label="${a.label}">
      <img src="${turl}" alt="">
      <div class="info"><div class="t">${a.label}</div><div class="s">${a.kind.toUpperCase()} · Drag onto slide →</div></div>
    </div>`;
  }).join('');

  // Composer Rail
  document.getElementById('reorder-cnt').textContent = `${STATE.reordersCompleted} moves`;
  const rl = document.getElementById('rail-list');
  rl.innerHTML = STATE.slides.map((s, idx) => {
    const act = idx === STATE.selectedSlideIdx ? 'active' : '';
    const mtag = s.primary_media ? `✓ ${s.primary_media}` : 'Drop media';
    return `<div class="s-item ${act}" data-slide-idx="${idx}" onclick="selectSlide(${idx})">
      <div class="s-num">${idx + 1}</div>
      <div class="s-info"><div class="st">${s.title}</div><div class="sm">${mtag}</div></div>
    </div>`;
  }).join('');

  // Current Slide Canvas
  const cur = STATE.slides[STATE.selectedSlideIdx];
  if (cur) {
    const cv = document.getElementById('slide-canvas');
    cv.className = 'slide-canvas' + (cur.theme === 'dark' ? ' dark' : '');
    document.getElementById('c-slide-tag').textContent = `SLIDE ${STATE.selectedSlideIdx + 1} / ${STATE.slides.length}  (${cur.id})`;
    document.getElementById('c-slide-layout').textContent = cur.layout || 'EXECUTIVE';
    document.getElementById('c-title').value = cur.title || '';
    document.getElementById('c-bullets').value = (cur.bullets || []).join('\\n');
    renderSlot('drop-primary', cur.primary_media, 'DROP PRIMARY CHART / IMAGE / VIDEO HERE');
    renderSlot('drop-secondary', cur.secondary_media, 'DROP SECONDARY VISUAL / VIDEO CLIP');
  }

  // QA View
  document.getElementById('qa-ver-lbl').textContent = STATE.qaVersion.toUpperCase();
  const qt = document.getElementById('qa-thumbs');
  qt.innerHTML = STATE.qaSlides.map((url, idx) => {
    const st = STATE.qaMarks[idx] || '';
    const cls = (idx === STATE.qaIdx ? 'active ' : '') + (st === 'approved' ? 'ok' : '');
    const badge = st === 'approved' ? '✓ OK' : (st === 'needs_fix' ? '⚠ FIX' : 'PENDING');
    return `<div class="qthumb ${cls}" onclick="selectQa(${idx})">
      <img src="${url}" alt="Slide ${idx+1}">
      <div class="s-info"><div class="st">Slide ${idx+1}</div><div class="sm">${badge}</div></div>
    </div>`;
  }).join('');
  if (STATE.qaSlides[STATE.qaIdx]) {
    document.getElementById('qa-img').src = STATE.qaSlides[STATE.qaIdx];
    document.getElementById('qa-slide-hdr').textContent = `Slide ${STATE.qaIdx + 1} / ${STATE.qaSlides.length} — LibreOffice ${STATE.qaVersion.toUpperCase()} Render`;
    document.getElementById('qa-status-lbl').textContent = (STATE.qaMarks[STATE.qaIdx] || 'PENDING').toUpperCase();
  }
}

function renderSlot(elId, assetId, placeholder) {
  const el = document.getElementById(elId);
  const a = STATE.assets.find(x => x.id === assetId);
  if (!a) {
    el.className = 'drop-zone';
    el.innerHTML = `<div class="drop-hint">${placeholder}</div>`;
    return;
  }
  el.className = 'drop-zone filled';
  if (a.kind === 'video') {
    el.innerHTML = `<video src="${a.url}" poster="${a.poster || ''}" autoplay muted loop playsinline></video><div class="drop-cap">🎬 VIDEO BOUND: ${a.label}</div>`;
  } else {
    el.innerHTML = `<img src="${a.url}" alt="${a.label}"><div class="drop-cap">✓ VISUAL BOUND: ${a.label}</div>`;
  }
}

function selectMedia(id) {
  STATE.selectedAssetId = id;
  const a = STATE.assets.find(x => x.id === id);
  if (!a) return;
  document.getElementById('prev-title').textContent = a.label;
  document.getElementById('prev-type').textContent = a.kind.toUpperCase() + ' · ' + (a.meta || '');
  const st = document.getElementById('preview-stage');
  if (a.kind === 'video') {
    if (!STATE.videosPreviewed.includes(a.id)) STATE.videosPreviewed.push(a.id);
    st.innerHTML = `<video id="prev-vid" src="${a.url}" controls autoplay muted loop playsinline></video>
      <div class="video-ctrls">
        <button class="btn terra" onclick="const v=document.getElementById('prev-vid'); v.currentTime=0; v.play();">▶ Play 0.0s</button>
        <button class="btn ghost" onclick="const v=document.getElementById('prev-vid'); v.currentTime=Math.min(v.duration||3, 2.5); v.play();">⏩ Scrub Mid</button>
        <button class="btn olive" onclick="switchTab('composer')">Use in Slide Composer →</button>
      </div>`;
  } else {
    st.innerHTML = `<img src="${a.url}" alt="${a.label}">
      <div class="video-ctrls">
        <button class="btn olive" onclick="switchTab('composer')">Drag into Slide Composer →</button>
      </div>`;
  }
  renderAll();
}

function selectSlide(idx) {
  STATE.selectedSlideIdx = idx;
  renderAll();
}

function updateSlideField(field, val) {
  const cur = STATE.slides[STATE.selectedSlideIdx];
  if (!cur) return;
  if (field === 'bullets') cur.bullets = val.split('\\n').filter(Boolean);
  else cur[field] = val;
  postAction('/api/slides', {slides: STATE.slides});
}

function selectQa(idx) {
  STATE.qaIdx = Math.max(0, Math.min(STATE.qaSlides.length - 1, idx));
  renderAll();
}
function qaStep(delta) { selectQa(STATE.qaIdx + delta); }
function qaMark(status) {
  STATE.qaMarks[STATE.qaIdx] = status;
  postAction('/api/qa_mark', {slide_idx: STATE.qaIdx, status});
  renderAll();
}

// Smooth Pointer Drag-and-Drop (works 100% reliably with real mouse drag events!)
document.addEventListener('mousedown', (e) => {
  const assetEl = e.target.closest('.drag-asset');
  if (assetEl) {
    DRAG = { kind: 'asset', assetId: assetEl.dataset.assetId, label: assetEl.dataset.label, startX: e.clientX, startY: e.clientY };
    return;
  }
  const slideEl = e.target.closest('.s-item');
  if (slideEl) {
    const idx = parseInt(slideEl.dataset.slideIdx, 10);
    DRAG = { kind: 'slide', slideIdx: idx, label: 'Move Slide ' + (idx + 1), startX: e.clientX, startY: e.clientY };
  }
});

document.addEventListener('mousemove', (e) => {
  if (!DRAG) return;
  const dist = Math.hypot(e.clientX - DRAG.startX, e.clientY - DRAG.startY);
  if (dist < 10) return;
  const g = document.getElementById('drag-ghost');
  g.style.display = 'block';
  g.style.left = e.clientX + 'px';
  g.style.top = e.clientY + 'px';
  g.textContent = (DRAG.kind === 'asset' ? '✦ ' : '⇅ ') + DRAG.label;

  document.querySelectorAll('.drop-zone').forEach(z => z.classList.remove('hover'));
  document.querySelectorAll('.s-item').forEach(s => s.classList.remove('drop-target'));
  const under = document.elementFromPoint(e.clientX, e.clientY);
  if (DRAG.kind === 'asset' && under) {
    const dz = under.closest('.drop-zone');
    if (dz) dz.classList.add('hover');
  } else if (DRAG.kind === 'slide' && under) {
    const si = under.closest('.s-item');
    if (si) si.classList.add('drop-target');
  }
});

document.addEventListener('mouseup', async (e) => {
  if (!DRAG) return;
  const curDrag = DRAG;
  DRAG = null;
  document.getElementById('drag-ghost').style.display = 'none';
  document.querySelectorAll('.drop-zone').forEach(z => z.classList.remove('hover'));
  document.querySelectorAll('.s-item').forEach(s => s.classList.remove('drop-target'));

  const dist = Math.hypot(e.clientX - curDrag.startX, e.clientY - curDrag.startY);
  if (dist < 16) return;
  const under = document.elementFromPoint(e.clientX, e.clientY);
  if (!under) return;

  if (curDrag.kind === 'asset') {
    const dz = under.closest('.drop-zone');
    if (dz && STATE.slides[STATE.selectedSlideIdx]) {
      const slot = dz.dataset.slot;
      STATE.slides[STATE.selectedSlideIdx][slot] = curDrag.assetId;
      STATE.dragsCompleted += 1;
      await postAction('/api/slides', {slides: STATE.slides, event: `drag_drop:${curDrag.assetId}->slide_${STATE.selectedSlideIdx+1}.${slot}`});
      renderAll();
    }
  } else if (curDrag.kind === 'slide') {
    const si = under.closest('.s-item');
    if (si) {
      const targetIdx = parseInt(si.dataset.slideIdx, 10);
      if (!isNaN(targetIdx) && targetIdx !== curDrag.slideIdx) {
        const [moved] = STATE.slides.splice(curDrag.slideIdx, 1);
        STATE.slides.splice(targetIdx, 0, moved);
        STATE.selectedSlideIdx = targetIdx;
        STATE.reordersCompleted += 1;
        await postAction('/api/slides', {slides: STATE.slides, event: `reorder:${curDrag.slideIdx+1}->${targetIdx+1}`});
        renderAll();
      }
    }
  }
});

syncFromServer();
</script>
</body>
</html>
"""


class StudioServer:
    def __init__(self, work_dir: Path, initial_slides: list[dict]):
        self.work_dir = work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.state = {
            "phase": "STAGE 1 · MEDIA & TERMINAL PIPELINE",
            "assets": [],
            "slides": initial_slides,
            "qa_version": "v1",
            "qa_slides": [],
            "qa_marks": {},
            "gates": {
                "1. Terminal Research & FFmpeg Video Clips": False,
                "2. Publication Data Charts & Hero Images": False,
                "3. Media Lab Video Scrub & Visual Check": False,
                "4. Drag-and-Drop Slide Assembly & Reorder": False,
                "5. Complex 10-Slide PPTX Build & LibreOffice Render": False,
                "6. Slide-by-Slide Visual QA & V2 FINAL Polish": False,
            },
            "deliverables": [],
            "drag_events": [],
        }
        self._save_manifest()
        self._srv = None
        self.port = 0

    def _save_manifest(self):
        (self.work_dir / "deck_manifest.json").write_text(
            json.dumps(
                {"slides": self.state["slides"], "assets": self.state["assets"]},
                indent=2,
                ensure_ascii=False,
            ) + "\n",
            encoding="utf-8",
        )

    def refresh_files(self):
        """Scan work_dir/media, work_dir/rendered_*, and work_dir/deliverables."""
        media_dir = self.work_dir / "media"
        assets = []
        if media_dir.exists():
            for p in sorted(media_dir.iterdir()):
                if p.suffix.lower() in (".png", ".jpg", ".jpeg") and not p.name.endswith("_poster.png"):
                    kb = p.stat().st_size / 1024
                    assets.append({
                        "id": p.stem,
                        "label": p.stem.replace("_", " ").title(),
                        "kind": "image",
                        "path": str(p),
                        "url": f"/files/media/{p.name}",
                        "meta": f"{kb:.0f} KB",
                    })
                elif p.suffix.lower() == ".mp4":
                    kb = p.stat().st_size / 1024
                    poster_p = media_dir / f"{p.stem}_poster.png"
                    assets.append({
                        "id": p.stem,
                        "label": p.stem.replace("_", " ").title(),
                        "kind": "video",
                        "path": str(p),
                        "url": f"/files/media/{p.name}",
                        "poster": f"/files/media/{poster_p.name}" if poster_p.exists() else "",
                        "meta": f"{kb:.0f} KB MP4",
                    })
        self.state["assets"] = assets

        rdir = self.work_dir / f"rendered_{self.state['qa_version']}"
        qa_urls = []
        if rdir.exists():
            for p in sorted(rdir.glob("*.png")):
                qa_urls.append(f"/files/rendered_{self.state['qa_version']}/{p.name}?v={int(time.time())%100000}")
        self.state["qa_slides"] = qa_urls

        deliv = []
        for p in sorted(self.work_dir.glob("*.pptx")) + sorted(self.work_dir.glob("*.pdf")):
            mb = p.stat().st_size / (1024 * 1024)
            deliv.append({"name": p.name, "size": f"{mb:.2f} MB"})
        self.state["deliverables"] = deliv
        self._save_manifest()

    def start(self) -> str:
        studio = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                parsed = urlparse(self.path)
                path = parsed.path
                if path in ("/", "/studio.html"):
                    body = STUDIO_HTML.encode("utf-8")
                    ctype = "text/html; charset=utf-8"
                elif path == "/api/state":
                    body = json.dumps(studio.state).encode("utf-8")
                    ctype = "application/json"
                elif path.startswith("/files/"):
                    rel = path[len("/files/"):]
                    fp = (studio.work_dir / rel).resolve()
                    if not str(fp).startswith(str(studio.work_dir.resolve())) or not fp.exists():
                        self.send_response(404)
                        self.end_headers()
                        return
                    body = fp.read_bytes()
                    ctype = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                if self.path == "/api/slides":
                    if "slides" in payload:
                        studio.state["slides"] = payload["slides"]
                    if "event" in payload:
                        studio.state["drag_events"].append(payload["event"])
                    studio._save_manifest()
                elif self.path == "/api/qa_mark":
                    idx = int(payload.get("slide_idx", 0))
                    studio.state["qa_marks"][idx] = str(payload.get("status", "approved"))
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._srv.server_address[1]
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.port}/studio.html"

    def stop(self):
        if self._srv:
            self._srv.shutdown()
