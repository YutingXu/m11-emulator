/* SPDX-License-Identifier: GPL-2.0-only
 * Copyright (C) 2026 m11-emulator contributors */
(() => {
  'use strict';
  const el = (id) => document.getElementById(id);
  const make = (tag, props, ...kids) => {
    const node = Object.assign(document.createElement(tag), props || {});
    node.append(...kids);
    return node;
  };
  const press = (node, on) => node.setAttribute('aria-pressed', on ? 'true' : 'false');

  const canvas = el('viewfinderCanvas');
  const ctx = canvas.getContext('2d', { alpha: false });
  const lcd = el('lcd-stage');
  const note = el('status-toast');
  let state = null;

  // ---- Talking to the emulator ------------------------------------------
  // Button presses, taps and nudges must each arrive, in order. Slider values
  // may be merged, since only the newest one matters.
  const EVENTS = ['button', 'touch', 'action', 'focus_delta_m', 'screen', 'clear_touch_roi'];
  const isEvent = (patch) => EVENTS.some((k) => k in patch);
  const queue = [];
  let sending = false;
  let dragging = null;

  function send(patch, message) {
    const last = queue[queue.length - 1];
    if (last && !isEvent(patch) && !isEvent(last.patch) && !('film_sim' in patch)) {
      Object.assign(last.patch, patch);
      last.message = message || last.message;
    } else {
      queue.push({ patch: { ...patch }, message });
    }
    pump();
  }

  async function request(url, options) {
    const resp = await fetch(url, { cache: 'no-store', signal: AbortSignal.timeout(20000), ...options });
    el('offline').hidden = true;
    return resp;
  }
  function lost() { el('offline').hidden = false; }

  async function pump() {
    if (sending) return;
    sending = true;
    while (queue.length) {
      const { patch, message } = queue.shift();
      try {
        const resp = await request('/api/control', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(patch),
        });
        const data = await resp.json();
        if (!resp.ok || !data.ok) {
          note.textContent = 'That didn’t work: ' + (data.error || resp.statusText);
          continue;
        }
        if (data.capture) blink();
        show(data.state);
        if (data.capture) {
          note.textContent = 'Saved ' + data.capture.png_name + (data.capture.dng_name ? ' and a DNG' : '') + '. See Shots.';
        } else if (message) {
          note.textContent = message;
        } else if (('button' in patch || 'screen' in patch) && data.state.menu_hint) {
          note.textContent = data.state.menu_hint;
        }
      } catch (_err) {
        queue.length = 0;
        lost();
      }
    }
    sending = false;
  }

  let timer = 0;
  async function poll() {
    window.clearTimeout(timer);
    // A hidden tab stops asking, but still loads once so it is ready when opened.
    if (!sending && !(document.hidden && state)) {
      try {
        const resp = await request('/api/state');
        if (resp.ok && !sending) show(await resp.json());
      } catch (_err) { lost(); }
    }
    const offline = !el('offline').hidden;
    window.clearTimeout(timer);
    timer = window.setTimeout(poll, offline ? 1500 : state && state.mode === 'firmware' ? 300 : 4000);
  }
  document.addEventListener('visibilitychange', () => { if (!document.hidden) poll(); });

  // ---- The screen --------------------------------------------------------
  let instance = null;
  let shownSeq = -1;
  let wantedSeq = -1;
  let loading = false;

  async function loadFrame(seq) {
    wantedSeq = seq;
    if (loading) return;
    loading = true;
    try {
      while (wantedSeq !== shownSeq) {
        const target = wantedSeq;
        const resp = await request('/api/frame.raw?seq=' + target);
        if (!resp.ok) break;
        const buf = await resp.arrayBuffer();
        const head = new DataView(buf, 0, 16);
        const w = head.getUint32(4, true);
        const h = head.getUint32(8, true);
        if (head.getUint32(0, false) !== 0x4D313152 || buf.byteLength !== 16 + w * h * 4) break;
        if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
        ctx.putImageData(new ImageData(new Uint8ClampedArray(buf, 16), w, h), 0, 0);
        shownSeq = head.getUint32(12, true);
        if (wantedSeq === target) break;
      }
    } catch (_err) { lost(); }
    loading = false;
  }

  function blink() {
    const c = el('shutter-curtain');
    c.classList.add('shut');
    window.setTimeout(() => c.classList.remove('shut'), 90);
  }

  // ---- Focus scale: position is even in 1/distance, like an engraved lens
  const NEAREST = 0.7;
  const toPos = (m) => (m == null ? 1 : Math.max(0, Math.min(1, 1 - NEAREST / m)));
  const toMetres = (p) => NEAREST / (1 - p);
  const metres = (m) => (m == null ? '∞' : m.toFixed(2) + ' m');
  const pct = (p) => (p * 100).toFixed(2) + '%';

  [0.7, 0.8, 0.9, 1, 1.2, 1.5, 2, 3, 5, 10, null].forEach((m) => {
    const tick = make('div', { className: [0.8, 0.9, 1.2, 10].includes(m) ? 'tick minor' : 'tick' },
      make('span', { textContent: m == null ? '∞' : String(m) }));
    tick.style.left = pct(toPos(m));
    el('focus-scale').append(tick);
  });

  const APERTURES = [1.4, 2, 2.8, 4, 5.6, 8, 11];
  APERTURES.forEach((f) => {
    const b = make('button', { type: 'button', textContent: 'f/' + f });
    b.dataset.f = f;
    b.addEventListener('click', () => send({ f_number: f }));
    el('aperture-stops').append(b);
  });

  // ---- Sliders and switches ----------------------------------------------
  // While a slider is in the hand, or changes are still queued, replies from
  // the server must not pull it back.
  function setValue(input, value) {
    if (input !== dragging && !queue.length) input.value = String(value);
  }
  function slider(id, outId, format, toPatch) {
    const input = el(id);
    input.addEventListener('input', () => {
      dragging = input;
      el(outId).textContent = format(Number(input.value));
      send(toPatch(Number(input.value)));
    });
    ['change', 'blur', 'pointercancel'].forEach((t) => input.addEventListener(t, () => { dragging = null; }));
    return (value) => {
      setValue(input, value);
      if (input !== dragging && !queue.length) el(outId).textContent = format(value);
    };
  }
  const percent = (v) => Math.round(v * 100) + '%';
  const signed = (v) => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(2);
  const setChrome = slider('chrome-slider', 'chrome-val', percent, (v) => ({ color_chrome: v }));
  const setChromeBlue = slider('chromeb-slider', 'chromeb-val', percent, (v) => ({ color_chrome_blue: v }));
  const setGrain = slider('grain-slider', 'grain-val', percent, (v) => ({ grain: v }));
  const setContrast = slider('contrast-slider', 'contrast-val', signed, (v) => ({ contrast: v }));
  const setSubject = slider('subject-slider', 'subject-val', metres, (v) => ({ subject_distance_m: v }));

  const ring = el('focus-slider');
  const ringDistance = (v) => { const d = toMetres(Math.min(v, 999) / 1000); return d > 10.5 ? null : Math.min(10, d); };
  const setRing = slider('focus-slider', 'focus-val', (v) => metres(ringDistance(v)), (v) => {
    const d = ringDistance(v);
    ring.setAttribute('aria-valuetext', d == null ? 'infinity' : metres(d));
    return { focus_distance_m: d == null ? 'infinity' : Number(d.toFixed(3)) };
  });

  const toggles = {
    'toggle-hud': 'focus_assist', 'toggle-pdaf': 'use_pdaf', 'toggle-dfd': 'use_dfd', 'toggle-dng': 'save_dng',
  };
  Object.entries(toggles).forEach(([id, key]) => {
    el(id).addEventListener('change', (e) => send({ [key]: e.target.checked }));
  });
  el('loupe-seg').addEventListener('click', (e) => {
    const zoom = e.target.dataset.zoom;
    if (zoom === '0') send({ show_loupe: false });
    else if (zoom) send({ show_loupe: true, loupe_zoom: Number(zoom), focus_assist: true });
  });
  el('peak-seg').addEventListener('click', (e) => {
    const peak = e.target.dataset.peak;
    if (peak) send(peak === 'none' ? { peaking_color: peak } : { peaking_color: peak, focus_assist: true });
  });
  el('btn-auto-subject').addEventListener('click', () => send({ clear_touch_roi: true }, 'Focusing on the subject.'));
  el('btn-reset-optics').addEventListener('click', () => send({ action: 'reset' }, 'Back to 2 m, f/1.4.'));
  el('sensor-select').addEventListener('change', (e) => send({ sensor_mode: e.target.value }));

  // ---- Looks ---------------------------------------------------------------
  let looksBuilt = false;
  let thumbKey = '';
  function buildLooks(film) {
    if (looksBuilt) return;
    looksBuilt = true;
    const add = (grid) => (look) => {
      const b = make('button', { type: 'button' },
        make('img', { alt: '', loading: 'lazy', width: 120, height: 80, draggable: false }), look.label);
      b.dataset.look = look.key;
      b.addEventListener('click', () => send({ film_sim: look.key }));
      el(grid).append(b);
    };
    film.simulations.forEach(add('look-grid'));
    film.recipes.forEach(add('recipe-grid'));
  }
  function showLooks(s) {
    buildLooks(s.film);
    const key = [s.instance, s.scene.source, s.scene.version, s.sensor_mode.is_monochrome].join('-');
    document.querySelectorAll('[data-look]').forEach((b) => {
      press(b, b.dataset.look === s.film.active_key);
      if (key !== thumbKey) {
        b.firstChild.src = '/api/look?key=' + encodeURIComponent(b.dataset.look) + '&v=' + encodeURIComponent(key);
      }
    });
    thumbKey = key;
  }

  // ---- Scene and uploads ---------------------------------------------------
  el('btn-scene-synthetic').addEventListener('click', () => send({ scene_source: 'synthetic' }));
  el('btn-scene-uploaded').addEventListener('click', () => {
    if (state && state.scene.has_uploaded_photo) send({ scene_source: 'uploaded' });
    else el('photo-upload').click();
  });
  el('btn-scene-upload').addEventListener('click', () => el('photo-upload').click());
  el('photo-upload').addEventListener('change', (e) => { upload(e.target.files[0]); e.target.value = ''; });

  // The browser opens the photo and sends a plain JPEG no larger than needed. That covers
  // formats the emulator's own decoder lacks (progressive, HEIC, WebP) and sideways photos.
  async function shrink(file) {
    const bitmap = await createImageBitmap(file);
    const scale = Math.min(1, 1920 / Math.max(bitmap.width, bitmap.height));
    const c = make('canvas', { width: Math.max(1, Math.round(bitmap.width * scale)), height: Math.max(1, Math.round(bitmap.height * scale)) });
    c.getContext('2d').drawImage(bitmap, 0, 0, c.width, c.height);
    const blob = await new Promise((done) => c.toBlob(done, 'image/jpeg', 0.95));
    if (!blob) throw new Error('could not encode');
    return blob;
  }

  async function upload(file) {
    if (!file) return;
    note.textContent = 'Opening ' + file.name + '…';
    let body;
    try {
      body = await shrink(file);
    } catch (_err) {
      note.textContent = 'This browser can’t open ' + file.name + '. Try a JPG or PNG.';
      return;
    }
    try {
      const resp = await request('/api/scene', {
        method: 'POST',
        headers: { 'Content-Type': body.type, 'X-Filename': encodeURIComponent(file.name) },
        body,
        signal: AbortSignal.timeout(120000),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) { note.textContent = 'Couldn’t open that photo: ' + (data.error || resp.statusText); return; }
      show(data.state);
      note.textContent = 'Using ' + file.name + '.';
    } catch (_err) { lost(); }
  }
  // Catch drops anywhere, so a near miss doesn't navigate away from the page.
  let dragDepth = 0;
  document.addEventListener('dragenter', () => { dragDepth += 1; lcd.classList.add('dragging'); });
  document.addEventListener('dragleave', () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) lcd.classList.remove('dragging'); });
  document.addEventListener('dragover', (e) => e.preventDefault());
  document.addEventListener('drop', (e) => {
    e.preventDefault();
    dragDepth = 0;
    lcd.classList.remove('dragging');
    upload(e.dataTransfer.files[0]);
  });

  // ---- Camera buttons, screen taps, keyboard -------------------------------
  const BUTTONS = {
    'btn-play': 'PLAY', 'btn-fn': 'FN', 'btn-menu': 'MENU', 'btn-up': 'UP', 'btn-down': 'DOWN', 'btn-left': 'LEFT',
    'btn-right': 'RIGHT', 'btn-center': 'CENTER', 'btn-half-shutter': 'HALF_SHUTTER', 'btn-shutter': 'SHUTTER',
  };
  Object.entries(BUTTONS).forEach(([id, name]) => el(id).addEventListener('click', () => send({ button: name })));

  lcd.addEventListener('click', (e) => {
    if (!el('boot').hidden) return;
    const box = lcd.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (e.clientX - box.left) / box.width));
    const y = Math.max(0, Math.min(1, (e.clientY - box.top) / box.height));
    const mark = el('touch-reticle');
    mark.style.left = pct(x);
    mark.style.top = pct(y);
    mark.classList.add('on');
    window.setTimeout(() => mark.classList.remove('on'), 700);
    send({ touch: { x, y, normalized: true } }, 'Focus point moved.');
  });

  const KEYS = {
    ArrowUp: { button: 'UP' }, ArrowDown: { button: 'DOWN' }, ArrowLeft: { button: 'LEFT' }, ArrowRight: { button: 'RIGHT' },
    Enter: { button: 'CENTER' }, ' ': { button: 'SHUTTER' }, '[': { focus_delta_m: -0.1 }, ']': { focus_delta_m: 0.1 },
    m: { button: 'MENU' }, p: { button: 'PLAY' },
  };
  document.addEventListener('keydown', (e) => {
    // Some keyboards type [ and ] with Alt or AltGr.
    const bracket = e.altKey && /^[[\]]$/.test(e.key);
    if (e.metaKey || ((e.ctrlKey || e.altKey) && !bracket) || el('help').open) return;
    // A slider keeps only the keys that move it.
    const slider = e.target.closest('input[type="range"]');
    if (slider ? /^(Arrow|Page|Home|End)/.test(e.key) : e.target.closest('input, select, textarea, [role="tablist"], pre')) return;
    // Enter and Space belong to whichever button has focus.
    if ((e.key === 'Enter' || e.key === ' ') && e.target.closest('button, a')) return;
    const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    const loupe = state && state.focus_assist.enabled && state.focus_assist.show_loupe;
    const patch = key === 'l' && state ? (loupe ? { show_loupe: false } : { show_loupe: true, focus_assist: true }) : KEYS[key];
    if (!patch) return;
    e.preventDefault();
    const steps = /^(Arrow|\[|\])/.test(key);
    if (e.repeat && (!steps || queue.length)) return;
    send(patch, 'focus_delta_m' in patch ? (patch.focus_delta_m < 0 ? 'Focusing nearer.' : 'Focusing farther.') : undefined);
  });
  // A mouse click leaves the button focused (not in Safari), and Space would press it again.
  document.addEventListener('click', (e) => { if (e.pointerType === 'mouse') e.target.closest('button')?.blur(); });
  el('btn-help').addEventListener('click', () => el('help').showModal());

  // ---- Tabs ----------------------------------------------------------------
  const tabs = [...document.querySelectorAll('[role="tab"]')];
  function openTab(tab) {
    tabs.forEach((t) => {
      const on = t === tab;
      t.setAttribute('aria-selected', on ? 'true' : 'false');
      t.tabIndex = on ? 0 : -1;
      el(t.getAttribute('aria-controls')).hidden = !on;
    });
    if (state) show(state);
  }
  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => openTab(tab));
    tab.addEventListener('keydown', (e) => {
      const to = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
      if (to === undefined) return;
      e.preventDefault();
      const next = tabs[(to + tabs.length) % tabs.length];
      next.focus();
      openTab(next);
    });
  });

  // ---- Drawing state -------------------------------------------------------
  const facts = (id, rows) => el(id).replaceChildren(...rows.filter((r) => r[1] != null).flatMap(([k, v]) => [
    make('dt', { textContent: k }), make('dd', { textContent: String(v) }),
  ]));

  const METHODS = {
    loca_plane: 'sharpness by depth', loca: 'colour fringing', pdaf: 'phase detection', dfd_2frame: 'depth from defocus', fused: 'several, combined',
  };
  const VERDICTS = {
    IN_FOCUS: 'In focus',
    FRONT_FOCUSED: 'Focused too near. Turn toward ∞',
    BACK_FOCUSED: 'Focused too far. Turn nearer',
  };

  function showFirmware(s) {
    const fw = s.firmware;
    const live = s.mode === 'firmware';
    const bar = el('fw-screen-bar');
    bar.hidden = !live;
    const boot = el('boot');
    const failed = live && fw.boot_stage === 'error';
    boot.hidden = !live || (fw.ready && !failed);
    boot.classList.toggle('failed', failed);
    if (!boot.hidden) {
      const hw = s.telemetry.firmware_hw || {};
      el('boot-title').textContent = failed ? 'The firmware stopped' : 'Booting firmware';
      el('boot-detail').textContent = failed
        ? fw.boot_error
        : hw.executed_instructions ? (hw.executed_instructions / 1e6).toFixed(0) + ' million instructions so far' : 'This takes a few seconds.';
    }
    el('mode-label').textContent = !live ? 'Simulated camera, no firmware loaded'
      : failed ? fw.name + ' stopped' : fw.ready ? 'Running ' + fw.name : 'Booting ' + fw.name;
    if (!live) return;
    if (!bar.childElementCount) {
      fw.screens.forEach((scr) => {
        const b = make('button', { type: 'button', textContent: scr.label, title: scr.note || '' });
        b.dataset.screen = scr.name;
        b.classList.toggle('unfilled', !scr.populated);
        b.addEventListener('click', () => send({ screen: scr.name }, scr.note || scr.label));
        bar.append(b);
      });
    }
    [...bar.children].forEach((b) => { press(b, b.dataset.screen === fw.active_screen); b.disabled = !fw.ready; });
  }

  let shotsKey = '';
  function showShots(cap) {
    el('capture-count').textContent = cap.count ? '(' + cap.count + ')' : '';
    el('shots-empty').hidden = cap.count > 0;
    const key = cap.recent.map((c) => c.png_name).join();
    if (key === shotsKey || el('pane-shots').hidden) return;
    shotsKey = key;
    const size = (n) => (n > 1048576 ? (n / 1048576).toFixed(1) + ' MB' : Math.round(n / 1024) + ' KB');
    el('capture-list').replaceChildren(...cap.recent.map((c) => {
      const links = make('div', {}, make('a', { href: c.png_url, download: c.png_name, textContent: 'PNG, ' + size(c.png_bytes) }));
      if (c.dng_url) links.append(make('a', { href: c.dng_url, download: c.dng_name, textContent: 'DNG, ' + size(c.dng_bytes) }));
      return make('li', {}, make('img', { src: c.png_url, alt: '', loading: 'lazy', draggable: false }),
        make('div', {}, make('strong', { textContent: c.film_label || c.film_sim }), make('p', { textContent: c.timestamp }), links));
    }));
  }

  function show(s) {
    state = s;
    if (s.instance !== instance) { // the server was restarted, so frame numbers start over
      instance = s.instance;
      shownSeq = -1;
      thumbKey = '';
    }
    showFirmware(s);
    press(el('btn-play'), s.playback_open);
    press(el('btn-menu'), !s.playback_open && (s.mode === 'firmware' ? s.firmware.menu_active && s.firmware.active_screen !== 'Menu_Image_Properties' : s.synthetic_menu_open));
    press(el('btn-fn'), !s.playback_open && s.mode === 'firmware' && s.firmware.active_screen === 'Menu_Image_Properties');

    // Lens
    const o = s.optics;
    const verdict = el('focus-verdict');
    verdict.dataset.state = s.focus.state;
    verdict.textContent = VERDICTS[s.focus.state] || 'Can’t judge focus here. Keep turning';
    // Several ring positions round to one distance: leave the ring alone if it already means this one.
    const at = ringDistance(Number(ring.value));
    if ((at == null ? null : Number(at.toFixed(3))) !== o.focus_distance_m) {
      setRing(o.focus_infinity ? 1000 : Math.round(toPos(o.focus_distance_m) * 1000));
    }
    if (!queue.length && !dragging) {
      el('focus-val').textContent = o.focus_infinity ? '∞' : metres(o.focus_distance_m);
      ring.setAttribute('aria-valuetext', o.focus_infinity ? 'infinity' : metres(o.focus_distance_m));
    }
    el('dof-val').textContent = 'Sharp from ' + metres(o.dof_near_m) + ' to ' + metres(o.dof_far_m);
    const from = toPos(o.dof_near_m);
    el('dof-band').style.left = pct(from);
    el('dof-band').style.width = pct(Math.max(0, toPos(o.dof_far_m) - from));
    el('subject-mark').style.left = pct(toPos(o.subject_distance_m));
    [...el('aperture-stops').children].forEach((b) => press(b, Math.abs(Number(b.dataset.f) - o.f_number) < 0.05));

    // Look
    el('look-name').textContent = s.film.active_label;
    showLooks(s);
    setChrome(s.film.color_chrome);
    setChromeBlue(s.film.color_chrome_blue);
    setGrain(s.film.grain);
    setContrast(s.film.contrast);

    // Focus
    const fa = s.focus_assist;
    el('toggle-hud').checked = fa.enabled;
    el('toggle-pdaf').checked = fa.use_pdaf;
    el('toggle-dfd').checked = fa.use_dfd;
    el('btn-auto-subject').disabled = !fa.custom_roi;
    [...el('loupe-seg').children].forEach((b) => press(b, Number(b.dataset.zoom) === (fa.show_loupe ? fa.loupe_zoom : 0)));
    [...el('peak-seg').children].forEach((b) => press(b, b.dataset.peak === fa.peaking_color));
    const subject = s.focus.subject;
    facts('focus-facts', [
      ['Measuring', fa.custom_roi ? 'where you tapped' : !subject ? 'the centre' : 'a detected ' + subject.kind],
      ['Defocus', signed(s.focus.defocus_score)],
      ['Sharpness', s.focus.sharpness.toFixed(0)],
      ['Confidence', percent(s.focus.confidence)],
      ['Method', METHODS[s.focus.method] || s.focus.method.replace(/_/g, ' ')],
    ]);

    // Scene
    const sc = s.scene;
    press(el('btn-scene-synthetic'), sc.source === 'synthetic');
    press(el('btn-scene-uploaded'), sc.source === 'uploaded');
    el('scene-note').textContent = {
      synthetic: 'A drawn target for checking focus and colour.',
      uploaded: (sc.uploaded_name || 'Your photo') + '. The centre is treated as the subject, everything else as background.',
    }[sc.source];
    setSubject(o.subject_distance_m);
    const select = el('sensor-select');
    if (!select.options.length) {
      s.sensor_modes.forEach((m) => select.append(make('option', { value: m.key, textContent: m.key.replace(/_/g, ' ') + (m.firmware_verified ? '' : ' (reference)') })));
    }
    if (!queue.length && select.value !== s.sensor_mode.key) select.value = s.sensor_mode.key;
    const m = s.sensor_mode;
    el('sensor-note').textContent = m.width + ' × ' + m.height + ', ' + m.bit_depth + '-bit, ' + m.fps + ' fps, ' + m.readout_ms + ' ms readout'
      + (m.firmware_verified ? '' : '. Not confirmed from firmware');

    // Shots
    el('toggle-dng').checked = s.capture.save_dng;
    showShots(s.capture);

    // System
    if (!el('pane-system').hidden) {
      const hw = s.telemetry.firmware_hw || {};
      facts('system-facts', [
        ['Mode', s.mode === 'firmware' ? 'Live firmware' : 'Simulation only'],
        ['Firmware', s.firmware.name],
        ['Emulated speed', hw.emulation_mips ? hw.emulation_mips.toFixed(1) + ' million instr/s' : null],
        ['Main cores', hw.cores],
        ['Screen updates', hw.osd_flushes],
        ['Screen size', s.viewfinder.width + ' × ' + s.viewfinder.height],
        ['Last render', s.viewfinder.render_ms.toFixed(1) + ' ms'],
        ['Acceleration', s.telemetry.simd.available ? s.telemetry.simd.arch.replace(/_/g, ' ') : 'none, running in pure Python'],
      ]);
      el('telemetry-note').textContent = s.mode === 'firmware'
        ? 'Read live from the emulated chip.' : 'Settings of the simulated sensor, not measurements. Load a firmware file to see real registers.';
      const pre = el('isp-json');
      const text = JSON.stringify({ isp: s.telemetry.isp, hardware: s.telemetry.firmware_hw, focus: s.focus.cues }, null, 2);
      if (pre.textContent !== text && window.getSelection().isCollapsed) pre.textContent = text;
    }

    loadFrame(s.frame_seq);
  }

  poll();
})();
