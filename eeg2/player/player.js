const el = id => document.getElementById(id);
const canvas = el('view'), slider = el('time'), button = el('play');
let yaw = 0, pitch = 0, zoom = 1, playing = false, serial = 0, pending = false;
let render = () => {}, lastTime = 0, carry = 0;

async function request(path) {
  const response = await fetch(path);
  if (!response.ok) throw Error('Ошибка чтения: ' + path);
  return response;
}

function groupBadgeClass(g) {
  const s = (g || '').toLowerCase();
  if (s.includes('wild')) return 'badge badge-wt';
  if (s.includes('het')) return 'badge badge-het';
  return 'badge badge-other';
}

function gridShape(n) {
  if (n <= 1) return [1, 1];
  if (n <= 2) return [2, 1];
  if (n <= 4) return [2, 2];
  return [4, 2];
}

async function start() {
  const info = await (await request('/info')).json();
  const coords = new Float32Array(await (await request('/positions')).arrayBuffer());
  const gl = canvas.getContext('webgl', {antialias: true});
  if (!gl) throw Error('Браузеру требуется WebGL.');

  const program = gl.createProgram();
  function shader(type, source) {
    const s = gl.createShader(type);
    gl.shaderSource(s, source); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s));
    gl.attachShader(program, s);
  }
  shader(gl.VERTEX_SHADER, `attribute vec3 pos; attribute float amp;
    uniform vec2 angle, aspect; uniform float scale, factor, floorAmp; uniform mediump float lit;
    varying mediump float strength;
    void main(){
      float x=cos(angle.x)*pos.x+sin(angle.x)*pos.z;
      float z=-sin(angle.x)*pos.x+cos(angle.x)*pos.z;
      float y=cos(angle.y)*pos.y-sin(angle.y)*z;
      float depth=sin(angle.y)*pos.y+cos(angle.y)*z;
      gl_Position=vec4(vec2(x,y)*aspect*scale/(1.0-depth*0.16),depth*0.2,1.);
      strength=clamp(amp/(amp+floorAmp),0.,1.);
      gl_PointSize=factor*mix(1.1,3.2+strength*3.2,lit);
    }`);
  shader(gl.FRAGMENT_SHADER, `precision mediump float; uniform float lit; varying mediump float strength;
    void main(){if(distance(gl_PointCoord,vec2(.5))>.5)discard;
      gl_FragColor=lit<.5?vec4(.28,.53,.64,.16):vec4(mix(vec3(.52,.20,.035),vec3(1.,.96,.62),strength),1.);}`);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);

  const u = name => gl.getUniformLocation(program, name);
  const pos = gl.getAttribLocation(program, 'pos'), amp = gl.getAttribLocation(program, 'amp');
  const bg = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, bg); gl.bufferData(gl.ARRAY_BUFFER, coords, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(pos); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

  let pointer;
  canvas.onpointerdown = e => { pointer = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); };
  canvas.onpointermove = e => {
    if (pointer) {
      yaw += (e.clientX - pointer[0]) * .008;
      pitch += (e.clientY - pointer[1]) * .008;
      pointer = [e.clientX, e.clientY];
      render();
    }
  };
  canvas.onlostpointercapture = () => { pointer = null; };
  canvas.onwheel = e => {
    e.preventDefault();
    zoom = Math.max(.2, Math.min(12, zoom * Math.exp(-e.deltaY * .001)));
    render();
  };

  if (info.live) {
    await startLiveMultiBrain(gl, u, pos, amp, bg, coords.length / 3, info);
  } else {
    await startOfflineReplay(gl, u, pos, amp, bg, coords.length / 3, info);
  }
}

async function startOfflineReplay(gl, u, pos, amp, bg, bgCount, info) {
  el('offlinePanel').classList.remove('hidden');
  el('livePanel').style.display = 'none';
  const fg = gl.createBuffer();
  gl.uniform1f(u('floorAmp'), Math.max(info.threshold, 0.000001) * 4);
  let count = 0;
  render = () => {
    const d = Math.min(devicePixelRatio, 2), w = Math.max(1, Math.round(canvas.clientWidth * d)), h = Math.max(1, Math.round(canvas.clientHeight * d));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, w, h); gl.clearColor(.027, .054, .075, 1); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform2f(u('angle'), yaw, pitch); gl.uniform2f(u('aspect'), Math.min(1, h / w), Math.min(1, w / h));
    gl.uniform1f(u('scale'), zoom * .82); gl.uniform1f(u('factor'), d);
    gl.bindBuffer(gl.ARRAY_BUFFER, bg); gl.vertexAttribPointer(pos, 3, gl.FLOAT, false, 0, 0);
    gl.disableVertexAttribArray(amp); gl.vertexAttrib1f(amp, 0); gl.uniform1f(u('lit'), 0);
    gl.drawArrays(gl.POINTS, 0, bgCount);
    if (count) {
      gl.bindBuffer(gl.ARRAY_BUFFER, fg); gl.vertexAttribPointer(pos, 3, gl.FLOAT, false, 16, 0);
      gl.enableVertexAttribArray(amp); gl.vertexAttribPointer(amp, 1, gl.FLOAT, false, 16, 12);
      gl.uniform1f(u('lit'), 1); gl.drawArrays(gl.POINTS, 0, count);
    }
  };
  for (const name of info.channels) el('channel').add(new Option(name));
  el('recording').textContent = info.recording; slider.max = info.samples;
  el('legend').textContent = info.amplitude
    ? 'Янтарные точки — активные нейроны. Чем выше амплитуда, тем ярче точка.'
    : 'Янтарные точки — выше порога. В этой записи сохранены только переключения.';
  let generation = 0;
  function pause() { generation++; playing = false; button.textContent = '▶ Пуск'; }
  async function frame() {
    const ticket = ++serial, t = Number(slider.value), c = el('channel').selectedIndex;
    const data = new Float32Array(await (await request('/frame?c=' + c + '&t=' + t)).arrayBuffer());
    if (ticket !== serial) return;
    count = data.length / 4; gl.bindBuffer(gl.ARRAY_BUFFER, fg); gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
    el('clock').textContent = t + ' / ' + info.samples + ' мс';
    el('status').textContent = 'Активных нейронов: ' + count.toLocaleString('ru-RU');
    render();
  }
  function error(e) { pause(); el('status').textContent = e.message; }
  async function tick(now, token) {
    if (!playing || token !== generation) return;
    carry += (now - lastTime) * Number(el('speed').value); lastTime = now;
    const advance = Math.floor(carry);
    if (advance && !pending) {
      carry -= advance; slider.value = Math.min(info.samples, Number(slider.value) + advance);
      pending = true;
      try { await frame(); } catch (e) { error(e); } finally { pending = false; }
      if (token === generation && Number(slider.value) >= info.samples) pause();
    }
    if (playing && token === generation) requestAnimationFrame(n => tick(n, token));
  }
  button.onclick = () => {
    if (playing) { pause(); return; }
    if (Number(slider.value) >= info.samples) slider.value = 0;
    playing = true; button.textContent = 'Ⅱ Пауза'; lastTime = performance.now(); carry = 0;
    const token = ++generation; requestAnimationFrame(n => tick(n, token));
  };
  slider.oninput = el('channel').onchange = () => { pause(); frame().catch(error); };
  el('reset').onclick = () => { yaw = pitch = 0; zoom = 1; render(); };
  new ResizeObserver(render).observe(canvas);
  await frame(); button.disabled = false;
}

async function startLiveMultiBrain(gl, u, pos, amp, bg, bgCount, initialInfo) {
  el('offlinePanel').classList.add('hidden');
  el('livePanel').style.display = 'block';
  el('recording').textContent = 'LIVE · Multi-Patient FlyWire v783';
  el('legend').textContent = 'Live-поток: реальные 3D-координаты FlyWire v783, одинаковая шкала амплитуд для всех мозгов, неблокирующая передача.';

  let liveInfo = initialInfo;
  const globalCh = el('globalChannel');
  for (const name of liveInfo.channels) globalCh.add(new Option(name));

  // Shared amplitude scale uniform across ALL displayed brains
  let sharedFloorAmp = Math.max(liveInfo.threshold || 0.001, 0.0001) * 4;
  el('ampScale').value = Math.log10(sharedFloorAmp).toFixed(2);
  const updateAmpLabel = () => {
    sharedFloorAmp = Math.pow(10, Number(el('ampScale').value));
    el('ampScaleOut').textContent = sharedFloorAmp.toFixed(4);
    render();
  };
  el('ampScale').oninput = updateAmpLabel;
  updateAmpLabel();

  const maxSlots = 8;
  const slots = [];
  for (let i = 0; i < maxSlots; i++) {
    slots.push({
      patientIdx: Math.min(i, Math.max(0, liveInfo.patients.length - 1)),
      channelIdx: 0,
      fg: gl.createBuffer(),
      count: 0,
      stepMs: 0,
      totalMs: 0,
      maxAmp: 0,
    });
  }

  let layoutCount = Math.min(2, Math.max(1, liveInfo.patients.length));
  el('layoutCount').value = String(layoutCount);

  function applyWtHetPreset(count) {
    const wt = liveInfo.patients.filter(p => (p.group || '').toLowerCase().includes('wild'));
    const het = liveInfo.patients.filter(p => (p.group || '').toLowerCase().includes('het'));
    const ch = globalCh.selectedIndex;
    for (let i = 0; i < count; i++) {
      const wantHet = (i % 2 === 1);
      const pool = wantHet ? (het.length ? het : liveInfo.patients) : (wt.length ? wt : liveInfo.patients);
      const picked = pool[Math.floor(i / 2) % pool.length];
      slots[i].patientIdx = picked ? picked.index : (i % liveInfo.patients.length);
      if (el('syncChannel').checked) slots[i].channelIdx = ch;
    }
    rebuildControlsAndLabels();
    sendWatch();
  }

  async function sendWatch() {
    const pairs = [];
    for (let i = 0; i < layoutCount; i++) pairs.push(`${slots[i].patientIdx}:${slots[i].channelIdx}`);
    try { await fetch('/live/watch?slots=' + pairs.join(',')); } catch (_) {}
  }

  function rebuildControlsAndLabels() {
    const [cols, rows] = gridShape(layoutCount);
    const labelsDiv = el('labels');
    labelsDiv.style.gridTemplateColumns = `repeat(${cols}, 1fr)`;
    labelsDiv.style.gridTemplateRows = `repeat(${rows}, 1fr)`;
    labelsDiv.innerHTML = '';
    const ctrlDiv = el('slotControls');
    ctrlDiv.innerHTML = '';

    for (let i = 0; i < layoutCount; i++) {
      const sl = slots[i];
      const pat = liveInfo.patients[sl.patientIdx] || {id: '—', group: ''};
      const chName = liveInfo.channels[sl.channelIdx] || ('Ch ' + sl.channelIdx);

      // Viewport overlay label
      const pane = document.createElement('div');
      pane.className = 'pane-label';
      pane.innerHTML = `<div class="pane-top"><span><strong>${pat.id}</strong> · ${chName}</span>`
        + `<span class="${groupBadgeClass(pat.group)}">${pat.group || 'N/A'}</span></div>`
        + `<div class="pane-bot" id="paneStat_${i}">t = ${sl.stepMs} / ${sl.totalMs} мс · акт.: ${sl.count}</div>`;
      labelsDiv.appendChild(pane);

      // Slot selector card
      const card = document.createElement('div');
      card.className = 'slot-card';
      const lbl = document.createElement('span');
      lbl.textContent = `#${i + 1}`;
      const selP = document.createElement('select');
      for (const p of liveInfo.patients) {
        const opt = new Option(`${p.id} (${p.group})`, String(p.index));
        if (p.index === sl.patientIdx) opt.selected = true;
        selP.add(opt);
      }
      selP.onchange = () => { sl.patientIdx = Number(selP.value); rebuildControlsAndLabels(); sendWatch(); };

      const selC = document.createElement('select');
      liveInfo.channels.forEach((cn, idx) => {
        const opt = new Option(cn, String(idx));
        if (idx === sl.channelIdx) opt.selected = true;
        selC.add(opt);
      });
      selC.onchange = () => {
        sl.channelIdx = Number(selC.value);
        if (el('syncChannel').checked) {
          globalCh.selectedIndex = sl.channelIdx;
          for (let j = 0; j < layoutCount; j++) slots[j].channelIdx = sl.channelIdx;
        }
        rebuildControlsAndLabels();
        sendWatch();
      };
      card.append(lbl, selP, selC);
      ctrlDiv.appendChild(card);
    }
    render();
  }

  render = () => {
    const d = Math.min(devicePixelRatio, 2);
    const w = Math.max(1, Math.round(canvas.clientWidth * d));
    const h = Math.max(1, Math.round(canvas.clientHeight * d));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }

    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, w, h);
    gl.clearColor(.027, .054, .075, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);

    const [cols, rows] = gridShape(layoutCount);
    const cellW = Math.max(1, Math.floor(w / cols));
    const cellH = Math.max(1, Math.floor(h / rows));
    gl.enable(gl.SCISSOR_TEST);
    gl.uniform2f(u('angle'), yaw, pitch);
    gl.uniform1f(u('scale'), zoom * .84);
    gl.uniform1f(u('factor'), d);
    gl.uniform1f(u('floorAmp'), sharedFloorAmp);

    for (let i = 0; i < layoutCount; i++) {
      const col = i % cols;
      const row = Math.floor(i / cols);
      const vx = col * cellW;
      const vy = h - (row + 1) * cellH; // WebGL origin is bottom-left
      gl.viewport(vx, vy, cellW, cellH);
      gl.scissor(vx, vy, cellW, cellH);
      gl.uniform2f(u('aspect'), Math.min(1, cellH / cellW), Math.min(1, cellW / cellH));

      // Shared immutable FlyWire coordinate cloud
      gl.bindBuffer(gl.ARRAY_BUFFER, bg);
      gl.vertexAttribPointer(pos, 3, gl.FLOAT, false, 0, 0);
      gl.disableVertexAttribArray(amp);
      gl.vertexAttrib1f(amp, 0);
      gl.uniform1f(u('lit'), 0);
      gl.drawArrays(gl.POINTS, 0, bgCount);

      // Active neurons for this brain (same floorAmp scale!)
      const sl = slots[i];
      if (sl.count > 0) {
        gl.bindBuffer(gl.ARRAY_BUFFER, sl.fg);
        gl.vertexAttribPointer(pos, 3, gl.FLOAT, false, 16, 0);
        gl.enableVertexAttribArray(amp);
        gl.vertexAttribPointer(amp, 1, gl.FLOAT, false, 16, 12);
        gl.uniform1f(u('lit'), 1);
        gl.drawArrays(gl.POINTS, 0, sl.count);
      }
    }
    gl.disable(gl.SCISSOR_TEST);
  };

  el('layoutCount').onchange = () => {
    layoutCount = Number(el('layoutCount').value);
    applyWtHetPreset(layoutCount);
  };
  el('presetWtHet').onclick = () => {
    layoutCount = Math.min(2, Math.max(1, liveInfo.patients.length));
    el('layoutCount').value = String(layoutCount);
    applyWtHetPreset(layoutCount);
  };
  globalCh.onchange = () => {
    const ch = globalCh.selectedIndex;
    for (let i = 0; i < layoutCount; i++) slots[i].channelIdx = ch;
    rebuildControlsAndLabels();
    sendWatch();
  };
  el('resetLive').onclick = () => { yaw = pitch = 0; zoom = 1; render(); };

  let livePaused = false;
  el('livePause').onclick = () => {
    livePaused = !livePaused;
    el('livePause').textContent = livePaused ? '▶ Возобновить' : 'Ⅱ Пауза потока';
  };

  new ResizeObserver(render).observe(canvas);
  applyWtHetPreset(layoutCount);

  let infoTick = 0;
  async function pollLoop() {
    while (true) {
      if (!livePaused) {
        try {
          if ((infoTick++ % 5) === 0) {
            liveInfo = await (await request('/live/info')).json();
            const tot = Math.max(1, liveInfo.total_patients || 1);
            const done = liveInfo.completed_patients || 0;
            const pct = Math.min(100, (100 * done) / tot);
            el('groupProgressBar').style.width = pct.toFixed(1) + '%';
            el('groupProgressText').textContent = `Прогресс группы: ${done} / ${tot} пациентов (${pct.toFixed(1)}%)`
              + (liveInfo.finished ? ' · Завершено' : '');
            el('groupThroughput').textContent = `Скорость: ${(liveInfo.throughput_patient_sec_per_sec || 0).toFixed(3)} пац·с/с · время: ${(liveInfo.elapsed_seconds || 0).toFixed(1)} с`;
          }
          await Promise.all(Array.from({length: layoutCount}, async (_, i) => {
            const sl = slots[i];
            const buf = await (await request(`/live/frame?p=${sl.patientIdx}&c=${sl.channelIdx}`)).arrayBuffer();
            if (buf.byteLength < 16) return;
            const hdr = new DataView(buf, 0, 16);
            sl.stepMs = hdr.getUint32(0, true);
            sl.count = hdr.getUint32(4, true);
            sl.totalMs = hdr.getUint32(8, true);
            sl.maxAmp = hdr.getFloat32(12, true);
            if (sl.count > 0) {
              const pts = new Float32Array(buf, 16);
              gl.bindBuffer(gl.ARRAY_BUFFER, sl.fg);
              gl.bufferData(gl.ARRAY_BUFFER, pts, gl.DYNAMIC_DRAW);
            }
            const st = el(`paneStat_${i}`);
            if (st) {
              st.textContent = `t = ${sl.stepMs} / ${sl.totalMs} мс · акт.: ${sl.count.toLocaleString('ru-RU')} · max: ${sl.maxAmp.toFixed(4)}`;
            }
          }));
          render();
          el('status').textContent = `Live-режим: ${layoutCount} мозг(а), общая шкала floorAmp=${sharedFloorAmp.toFixed(4)}`;
        } catch (e) {
          el('status').textContent = 'Ожидание потока LiveVizHub: ' + e.message;
        }
      }
      await new Promise(r => setTimeout(r, 60));
    }
  }
  pollLoop();
}

start().catch(e => { el('status').textContent = e.message; });
