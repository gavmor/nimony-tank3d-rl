#!/usr/bin/env node
/**
 * Comprehensive verification harness for play.html (Issues #34, #47, #57, #62, #68).
 *
 * Executes the ACTUAL inline JavaScript extracted verbatim from play.html inside
 * Node.js `vm` with a lightweight mock DOM & WebGL1 seam (zero external deps,
 * zero network access, non-mutating on play.html).
 */
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');
const PLAY_HTML_PATH = path.join(REPO_ROOT, 'play.html');
const EXPORTER_PATH = path.join(REPO_ROOT, 'scripts', 'export_play_weights.py');
const PHYS_REF_SRC = path.join(REPO_ROOT, 'tests', 'test_play_physics_ref.nim');
const PHYS_REF_BIN = path.join(REPO_ROOT, 'build', 'test_play_physics_ref');

// Documented verification tolerances (also recorded in docs/play_html_parity.md)
const TOL = {
  // JS Float32Array weights + Float64 accumulators vs Python Float64 Q8 reference (measured <= 6.3e-8)
  policyJsVsPyQ8: 1e-5,
  // Quantized int8 Q8 vs original float32 weights (measured: duel=0.010838, solo=0.009165)
  policyJsVsPyFloat32: 0.02,
  // Terrain & static soil sampling (JS float64 vs Nimony float32; measured <= 1e-6)
  soilSample: 1e-5,
  gridHeight: 2e-5,
  gridRut: 2e-5,
  gridSoftness: 1e-5,
  // Static settling & belly contact (25-30 ticks; measured <= 1e-5)
  tankPosShort: 1e-4,
  tankVelShort: 2e-4,
  tankQuatShort: 1e-4,
  // 60-tick coupled 2-tank driving + rutting + HE shell flight/impact/crater/shockwave (measured <= 1.2e-5)
  multiDrivePos: 2e-4,
  multiDriveVel: 2e-4,
  multiDriveQuat: 2e-4,
  multiDriveGrid: 2e-4,
  multiDriveCarved: 2e-4,
  multiDriveObs: 2e-4,
};

function readPlayHtml() {
  return fs.readFileSync(PLAY_HTML_PATH, 'utf8');
}

function extractInlineScript(html) {
  const matches = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
  assert.equal(matches.length, 1, `Expected exactly 1 inline <script> in play.html, found ${matches.length}`);
  return matches[0][1];
}

function parseInitialHiddenIds(html) {
  const hiddenIds = new Set();
  for (const m of html.matchAll(/id="([^"]+)"[^>]*class="([^"]*)"/g)) {
    if (m[2].split(/\s+/).includes('hidden')) hiddenIds.add(m[1]);
  }
  for (const m of html.matchAll(/class="([^"]*)"[^>]*id="([^"]+)"/g)) {
    if (m[1].split(/\s+/).includes('hidden')) hiddenIds.add(m[2]);
  }
  return hiddenIds;
}

function createMockElement(id, initiallyHidden = false) {
  const classes = new Set(initiallyHidden ? ['hidden'] : []);
  const listeners = new Map();
  return {
    id,
    textContent: '',
    innerHTML: '',
    className: initiallyHidden ? 'hidden' : '',
    width: id === 'minimap' ? 160 : 960,
    height: id === 'minimap' ? 120 : 540,
    clientWidth: 960,
    clientHeight: 540,
    style: {},
    focused: false,
    classList: {
      add(...cls) { for (const c of cls) classes.add(c); },
      remove(...cls) { for (const c of cls) classes.delete(c); },
      contains(c) { return classes.has(c); },
      toggle(c, force) {
        if (force === undefined) {
          if (classes.has(c)) { classes.delete(c); return false; }
          classes.add(c); return true;
        }
        if (force) classes.add(c); else classes.delete(c);
        return !!force;
      },
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatchEvent(ev) {
      const fns = listeners.get(ev.type) || [];
      for (const fn of fns) fn(ev);
      return !ev.defaultPrevented;
    },
    focus() { this.focused = true; },
    setPointerCapture() {},
    getBoundingClientRect() { return { left: 0, top: 0, width: 960, height: 540 }; },
    getContext() { return null; },
  };
}

function createMockWebGL(opts = {}) {
  const stats = {
    createShaderCount: 0,
    compileShaderCount: 0,
    createProgramCount: 0,
    linkProgramCount: 0,
    createBufferCount: 0,
    bufferDataCount: 0,
    drawCalls: 0,
    renderCalls: 0,
    deletedShaders: 0,
    deletedPrograms: 0,
  };
  let nextId = 1;
  let contextLost = false;

  const gl = {
    VERTEX_SHADER: 0x8B31,
    FRAGMENT_SHADER: 0x8B30,
    COMPILE_STATUS: 0x8B81,
    LINK_STATUS: 0x8B82,
    ARRAY_BUFFER: 0x8892,
    ELEMENT_ARRAY_BUFFER: 0x8893,
    STATIC_DRAW: 0x88E4,
    DYNAMIC_DRAW: 0x88E8,
    FLOAT: 0x1406,
    TRIANGLES: 0x0004,
    UNSIGNED_SHORT: 0x1403,
    COLOR_BUFFER_BIT: 0x4000,
    DEPTH_BUFFER_BIT: 0x0100,
    DEPTH_TEST: 0x0B71,

    _stats: stats,
    _setLost(v) { contextLost = !!v; },
    _resetRenderCalls() { stats.drawCalls = 0; stats.renderCalls = 0; },

    isContextLost() { return contextLost; },
    createShader(type) {
      stats.createShaderCount++;
      if (opts.nullShaderType === type) return null;
      return { id: nextId++, type, src: '' };
    },
    shaderSource(s, src) { if (s) s.src = src; },
    compileShader() { stats.compileShaderCount++; },
    getShaderParameter(s, pname) {
      if (pname !== gl.COMPILE_STATUS) return true;
      if (opts.failVertexCompile && s.type === gl.VERTEX_SHADER) return false;
      if (opts.failFragmentCompile && s.type === gl.FRAGMENT_SHADER) return false;
      return true;
    },
    getShaderInfoLog(s) {
      if (opts.failVertexCompile && s.type === gl.VERTEX_SHADER) {
        return opts.vertexLog || "ERROR: 0:12: 'broken_vert' : undeclared identifier";
      }
      if (opts.failFragmentCompile && s.type === gl.FRAGMENT_SHADER) {
        return opts.fragmentLog || "ERROR: 0:9: syntax error in fragment shader";
      }
      return '';
    },
    deleteShader() { stats.deletedShaders++; },
    createProgram() {
      stats.createProgramCount++;
      if (opts.nullProgram) return null;
      return { id: nextId++, shaders: [] };
    },
    attachShader(p, s) { if (p) p.shaders.push(s); },
    linkProgram() { stats.linkProgramCount++; },
    getProgramParameter(_p, pname) {
      if (pname === gl.LINK_STATUS && opts.failLink) return false;
      return true;
    },
    getProgramInfoLog() {
      return opts.failLink ? (opts.linkLog || 'ERROR: varying vCol type mismatch during link') : '';
    },
    deleteProgram() { stats.deletedPrograms++; },
    useProgram() { stats.renderCalls++; },
    getAttribLocation(_p, name) { return name === 'aPos' ? 0 : (name === 'aNorm' ? 1 : 2); },
    getUniformLocation(_p, name) { return { uniform: name }; },
    createBuffer() {
      stats.createBufferCount++;
      return { id: nextId++ };
    },
    bindBuffer() {},
    bufferData() { stats.bufferDataCount++; },
    enableVertexAttribArray() {},
    vertexAttribPointer() {},
    viewport() { stats.renderCalls++; },
    clearColor() { stats.renderCalls++; },
    clear() { stats.renderCalls++; },
    enable() { stats.renderCalls++; },
    uniformMatrix4fv() { stats.renderCalls++; },
    uniform3fv() { stats.renderCalls++; },
    uniform3f() { stats.renderCalls++; },
    uniform1f() { stats.renderCalls++; },
    drawArrays() { stats.drawCalls++; stats.renderCalls++; },
    drawElements() { stats.drawCalls++; stats.renderCalls++; },
  };
  return gl;
}

function createMock2dContext() {
  return {
    fillStyle: '',
    strokeStyle: '',
    lineWidth: 1,
    fillRect() {},
    beginPath() {},
    arc() {},
    fill() {},
    moveTo() {},
    lineTo() {},
    stroke() {},
  };
}

function loadPlayHtmlSandbox({ html = readPlayHtml(), glOpts = {}, nullWebGL = false, transformScript = null } = {}) {
  const hiddenIds = parseInitialHiddenIds(html);
  const elements = new Map();
  const mockGl = nullWebGL ? null : createMockWebGL(glOpts);
  const mock2d = createMock2dContext();

  const getEl = (id) => {
    if (!elements.has(id)) {
      const el = createMockElement(id, hiddenIds.has(id));
      if (id === 'gl') {
        el.getContext = (kind) => (kind === 'webgl' ? mockGl : null);
      } else if (id === 'minimap') {
        el.getContext = (kind) => (kind === '2d' ? mock2d : null);
      }
      elements.set(id, el);
    }
    return elements.get(id);
  };

  const logs = { log: [], info: [], warn: [], error: [] };
  let rafSeq = 0;
  let rafScheduledCount = 0;
  let rafCanceledCount = 0;
  const rafQueue = new Map();
  let nowMs = 1000;

  const sandbox = {
    console: {
      log: (...a) => logs.log.push(a.join(' ')),
      info: (...a) => logs.info.push(a.join(' ')),
      warn: (...a) => logs.warn.push(a.join(' ')),
      error: (...a) => logs.error.push(a.join(' ')),
    },
    atob: globalThis.atob,
    Uint8Array, Int8Array, Float32Array, Uint16Array, DataView, ArrayBuffer, Math, Number, Array, Object, Error, String, Set, Map,
    performance: { now: () => nowMs },
    requestAnimationFrame(fn) {
      const id = ++rafSeq;
      rafScheduledCount++;
      rafQueue.set(id, fn);
      return id;
    },
    cancelAnimationFrame(id) {
      if (rafQueue.delete(id)) rafCanceledCount++;
    },
    document: {
      documentElement: { classList: { contains: () => false } },
      getElementById: getEl,
    },
    window: {
      devicePixelRatio: 1,
      addEventListener() {},
    },
  };
  sandbox.globalThis = sandbox;

  let scriptSrc = extractInlineScript(html);
  if (transformScript) {
    scriptSrc = transformScript(scriptSrc);
  }
  const probeTail = `
;globalThis.__play = {
  PPO_ACTOR_Q8_B64, PPO_DUEL_Q8_B64, PPO_SOLO, PPO_DUEL,
  OBS_DIM, ACT_DIM, DUEL_OBS_DIM, DUEL_ACT_DIM,
  decodePpoQ8, forwardPpoActor, ppoAct, actDuelGreedy,
  GridW, GridD, GridCells, Dt, Checkpoints,
  createSoilGrid, initCircuit, sampleSoil, carveMultiPassRut, blastCrater,
  createTank, stepTank3D, resolveTankCollision, fireTankShell, angleDiff,
  buildObs, buildDuelObs, v3, vAdd, vMul, rotVec,
  renderFrame, loop, initWebGLResources, rebuildTerrainMesh,
  getState: () => ({ glReady, glContextLost, glFatalError, rafId, grid, stats, human, ai, shells, vfx }),
  setSim: (g, st, h, a, sh) => { grid = g; stats = st; human = h; ai = a; shells = sh; },
};
`;
  const ctx = vm.createContext(sandbox);
  vm.runInContext(scriptSrc + probeTail, ctx, { filename: 'play.html' });

  return {
    play: sandbox.__play,
    gl: mockGl,
    canvas: getEl('gl'),
    getEl,
    logs,
    getRafStats: () => ({
      scheduled: rafScheduledCount,
      canceled: rafCanceledCount,
      pending: rafQueue.size,
    }),
    advanceMs: (dt) => { nowMs += dt; },
    runNextRaf() {
      const first = rafQueue.entries().next();
      if (first.done) return false;
      const [id, fn] = first.value;
      rafQueue.delete(id);
      fn(nowMs);
      return true;
    },
  };
}

function makeSyntheticEvent(type) {
  return {
    type,
    defaultPrevented: false,
    preventDefault() { this.defaultPrevented = true; },
  };
}

function runExporter(args) {
  return execFileSync('python3', [EXPORTER_PATH, ...args], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
  });
}

function expectExporterFail(args, label) {
  let failed = false;
  let stderr = '';
  try {
    runExporter(args);
  } catch (err) {
    failed = true;
    stderr = String(err.stderr || err.message || '');
  }
  assert.equal(failed, true, `${label}: expected export_play_weights.py to fail`);
  return stderr;
}

function maxArrDiff(a, b) {
  assert.equal(a.length, b.length, `array length mismatch: ${a.length} vs ${b.length}`);
  let mx = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > mx) mx = d;
  }
  return mx;
}

function maxVec3Diff(a, b) {
  return Math.max(Math.abs(a.x - b.x), Math.abs(a.y - b.y), Math.abs(a.z - b.z));
}

function maxQuatDiff(a, b) {
  // Account for q == -q quaternion double cover
  const dPos = Math.max(Math.abs(a.x - b.x), Math.abs(a.y - b.y), Math.abs(a.z - b.z), Math.abs(a.w - b.w));
  const dNeg = Math.max(Math.abs(a.x + b.x), Math.abs(a.y + b.y), Math.abs(a.z + b.z), Math.abs(a.w + b.w));
  return Math.min(dPos, dNeg);
}

// ---------------------------------------------------------------------------
// 0. Offline single-file invariant
// ---------------------------------------------------------------------------
function testOfflineInvariant() {
  const html = readPlayHtml();
  const forbidden = [
    /https?:\/\//i,
    /<script[^>]+src=/i,
    /<link[^>]+rel=["']stylesheet["']/i,
  ];
  for (const re of forbidden) {
    assert.equal(re.test(html), false, `play.html must stay 100% offline (matched ${re})`);
  }
  console.log('[PASS] offline: play.html has zero external URLs, CDN links, or script/CSS fetches');
}

// ---------------------------------------------------------------------------
// 1. Issue #34: Duel H256 Q8 payload & actual browser JS inference parity
// ---------------------------------------------------------------------------
function testIssue34DuelPolicy() {
  const html = readPlayHtml();
  const refJson = runExporter(['--weights', 'assets/ppo_weights_h256_duel.bin', '--check', 'play.html', '--dump-ref-json']);
  const ref = JSON.parse(refJson);

  // Negative test: altered duel payload in a temp copy must be detected by --check
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'play-duel-'));
  try {
    const badHtmlPath = path.join(tmpDir, 'play_bad_duel.html');
    const flipChar = ref.b64[40] === 'A' ? 'B' : 'A';
    const badB64 = ref.b64.slice(0, 40) + flipChar + ref.b64.slice(41);
    const badHtml = html.replace(`const PPO_DUEL_Q8_B64 = "${ref.b64}";`, `const PPO_DUEL_Q8_B64 = "${badB64}";`);
    assert.notEqual(badHtml, html);
    fs.writeFileSync(badHtmlPath, badHtml, 'utf8');
    const errOut = expectExporterFail(
      ['--weights', 'assets/ppo_weights_h256_duel.bin', '--check', badHtmlPath],
      '#34 altered duel payload'
    );
    assert.match(errOut, /PPO_DUEL_Q8_B64 differs/, `Expected mismatch diagnostic, got: ${errOut}`);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }

  // Execute ACTUAL browser decodePpoQ8 & forwardPpoActor / actDuelGreedy in Node vm
  const sb = loadPlayHtmlSandbox({ html });
  const { PPO_DUEL, PPO_DUEL_Q8_B64, forwardPpoActor, actDuelGreedy, decodePpoQ8 } = sb.play;
  assert.equal(PPO_DUEL_Q8_B64, ref.b64, 'Embedded PPO_DUEL_Q8_B64 must match regenerated payload');
  assert.equal(PPO_DUEL.obsDim, 28);
  assert.equal(PPO_DUEL.hid, 256);
  assert.equal(PPO_DUEL.actDim, 4);

  let maxJsVsQ8 = 0;
  let maxJsVsFp = 0;
  const outMin = [Infinity, Infinity, Infinity, Infinity];
  const outMax = [-Infinity, -Infinity, -Infinity, -Infinity];

  for (let i = 0; i < ref.obs.length; i++) {
    const obsF32 = new Float32Array(ref.obs[i]);
    const yJs = Array.from(actDuelGreedy(obsF32));
    assert.equal(yJs.length, 4);
    for (let k = 0; k < 4; k++) {
      assert.ok(Number.isFinite(yJs[k]), `Non-finite duel output[${k}]`);
      maxJsVsQ8 = Math.max(maxJsVsQ8, Math.abs(yJs[k] - ref.y_q8[i][k]));
      maxJsVsFp = Math.max(maxJsVsFp, Math.abs(yJs[k] - ref.y_fp[i][k]));
      outMin[k] = Math.min(outMin[k], yJs[k]);
      outMax[k] = Math.max(outMax[k], yJs[k]);
    }
  }

  assert.ok(maxJsVsQ8 <= TOL.policyJsVsPyQ8, `Duel JS vs Py-Q8 err ${maxJsVsQ8} > ${TOL.policyJsVsPyQ8}`);
  assert.ok(maxJsVsFp <= TOL.policyJsVsPyFloat32, `Duel JS vs Py-f32 err ${maxJsVsFp} > ${TOL.policyJsVsPyFloat32}`);
  // Exercise all 4 outputs meaningfully (both negative and positive values; fireTrigger crosses 0.10)
  for (let k = 0; k < 4; k++) {
    assert.ok(outMin[k] < -0.2 && outMax[k] > 0.2, `Duel output[${k}] range too narrow: [${outMin[k]}, ${outMax[k]}]`);
  }

  // Negative control 1: perturbed JS weight must fail tolerance check
  const netPerturb = decodePpoQ8(PPO_DUEL_Q8_B64, 28, 256, 4);
  netPerturb.W3[0] += 0.5;
  let perturbErr = 0;
  for (let i = 0; i < ref.obs.length; i++) {
    const yBad = Array.from(forwardPpoActor(netPerturb, new Float32Array(ref.obs[i])));
    perturbErr = Math.max(perturbErr, maxArrDiff(yBad, ref.y_q8[i]));
  }
  assert.ok(perturbErr > TOL.policyJsVsPyFloat32, `Expected weight perturbation error > ${TOL.policyJsVsPyFloat32}, got ${perturbErr}`);

  // Negative control 2: swapped tensor order (swap W1 rows) must fail tolerance check
  const netSwapped = decodePpoQ8(PPO_DUEL_Q8_B64, 28, 256, 4);
  for (let j = 0; j < 28; j++) {
    const tmp = netSwapped.W1[j];
    netSwapped.W1[j] = netSwapped.W1[28 + j];
    netSwapped.W1[28 + j] = tmp;
  }
  let swapErr = 0;
  for (let i = 0; i < ref.obs.length; i++) {
    const ySwap = Array.from(forwardPpoActor(netSwapped, new Float32Array(ref.obs[i])));
    swapErr = Math.max(swapErr, maxArrDiff(ySwap, ref.y_q8[i]));
  }
  assert.ok(swapErr > TOL.policyJsVsPyQ8, `Expected tensor-order swap error > ${TOL.policyJsVsPyQ8}, got ${swapErr}`);

  console.log(
    `[PASS] #34 duel Q8: exact payload match (74268B), JS-vs-PyQ8 maxErr=${maxJsVsQ8.toExponential(2)} ` +
    `(tol=${TOL.policyJsVsPyQ8}), JS-vs-PyF32 maxErr=${maxJsVsFp.toFixed(6)} (tol=${TOL.policyJsVsPyFloat32}), ` +
    `all 4 outputs exercised, negative controls caught (perturb=${perturbErr.toFixed(4)}, swap=${swapErr.toFixed(4)})`
  );
}

// ---------------------------------------------------------------------------
// 2. Issue #47: Solo H48 reproducible export, provenance & JS inference parity
// ---------------------------------------------------------------------------
function testIssue47SoloH48Policy() {
  const html = readPlayHtml();
  const refJson = runExporter(['--weights', 'assets/ppo_weights_h48.bin', '--check', 'play.html', '--dump-ref-json']);
  const ref = JSON.parse(refJson);

  // Also verify combined --check-all non-mutating guard
  runExporter(['--check-all', 'play.html']);

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'play-solo-'));
  try {
    // Negative test: altered solo payload is caught by --check and --check-all
    const badHtmlPath = path.join(tmpDir, 'play_bad_solo.html');
    const flipChar = ref.b64[20] === 'A' ? 'B' : 'A';
    const badB64 = ref.b64.slice(0, 20) + flipChar + ref.b64.slice(21);
    const badHtml = html.replace(`const PPO_ACTOR_Q8_B64 = "${ref.b64}";`, `const PPO_ACTOR_Q8_B64 = "${badB64}";`);
    assert.notEqual(badHtml, html);
    fs.writeFileSync(badHtmlPath, badHtml, 'utf8');
    const errOut = expectExporterFail(
      ['--weights', 'assets/ppo_weights_h48.bin', '--check', badHtmlPath],
      '#47 altered solo payload'
    );
    assert.match(errOut, /PPO_ACTOR_Q8_B64 differs/, `Expected solo mismatch diagnostic, got: ${errOut}`);
    expectExporterFail(['--check-all', badHtmlPath], '#47 --check-all altered solo payload');

    // Optional --patch round-trip on temp copy (never mutates real play.html)
    const patchHtmlPath = path.join(tmpDir, 'play_patch_solo.html');
    const staleHtml = html.replace(`const PPO_ACTOR_Q8_B64 = "${ref.b64}";`, 'const PPO_ACTOR_Q8_B64 = "STALE";');
    fs.writeFileSync(patchHtmlPath, staleHtml, 'utf8');
    runExporter(['--weights', 'assets/ppo_weights_h48.bin', '--patch', patchHtmlPath]);
    assert.equal(fs.readFileSync(patchHtmlPath, 'utf8'), html, '--patch must reproduce play.html byte-for-byte');
    runExporter(['--check-all', patchHtmlPath]);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }

  // Execute ACTUAL browser PPO_SOLO / ppoAct / decodePpoQ8
  const sb = loadPlayHtmlSandbox({ html });
  const { PPO_SOLO, PPO_ACTOR_Q8_B64, ppoAct, decodePpoQ8, forwardPpoActor } = sb.play;
  assert.equal(PPO_ACTOR_Q8_B64, ref.b64, 'Embedded PPO_ACTOR_Q8_B64 must match regenerated H48 payload');
  assert.equal(PPO_SOLO.obsDim, 21);
  assert.equal(PPO_SOLO.hid, 48);
  assert.equal(PPO_SOLO.actDim, 2);
  assert.deepEqual(
    [PPO_SOLO.W1.length, PPO_SOLO.B1.length, PPO_SOLO.W2.length, PPO_SOLO.B2.length, PPO_SOLO.W3.length, PPO_SOLO.B3.length],
    [48 * 21, 48, 48 * 48, 48, 2 * 48, 2]
  );

  // Verify decoded float32 scales match exporter scales exactly
  const rawBuf = Buffer.from(PPO_ACTOR_Q8_B64, 'base64');
  assert.equal(rawBuf.length, 3530);
  for (let i = 0; i < 6; i++) {
    const sc = rawBuf.readFloatLE(i * 4);
    assert.equal(sc, ref.scales[i], `Solo scale[${i}] mismatch`);
  }

  let maxJsVsQ8 = 0;
  let maxJsVsFp = 0;
  const outMin = [Infinity, Infinity];
  const outMax = [-Infinity, -Infinity];
  for (let i = 0; i < ref.obs.length; i++) {
    const yJs = Array.from(ppoAct(new Float32Array(ref.obs[i])));
    assert.equal(yJs.length, 2);
    for (let k = 0; k < 2; k++) {
      assert.ok(Number.isFinite(yJs[k]));
      maxJsVsQ8 = Math.max(maxJsVsQ8, Math.abs(yJs[k] - ref.y_q8[i][k]));
      maxJsVsFp = Math.max(maxJsVsFp, Math.abs(yJs[k] - ref.y_fp[i][k]));
      outMin[k] = Math.min(outMin[k], yJs[k]);
      outMax[k] = Math.max(outMax[k], yJs[k]);
    }
  }
  assert.ok(maxJsVsQ8 <= TOL.policyJsVsPyQ8, `Solo JS vs Py-Q8 err ${maxJsVsQ8} > ${TOL.policyJsVsPyQ8}`);
  assert.ok(maxJsVsFp <= TOL.policyJsVsPyFloat32, `Solo JS vs Py-f32 err ${maxJsVsFp} > ${TOL.policyJsVsPyFloat32}`);
  for (let k = 0; k < 2; k++) {
    assert.ok(outMax[k] - outMin[k] > 0.25, `Solo output[${k}] range too narrow: [${outMin[k]}, ${outMax[k]}]`);
  }

  // Negative control: perturbed solo weight fails
  const soloPerturb = decodePpoQ8(PPO_ACTOR_Q8_B64, 21, 48, 2);
  soloPerturb.W3[0] += 0.5;
  let perturbErr = 0;
  for (let i = 0; i < ref.obs.length; i++) {
    const yBad = Array.from(forwardPpoActor(soloPerturb, new Float32Array(ref.obs[i])));
    perturbErr = Math.max(perturbErr, maxArrDiff(yBad, ref.y_q8[i]));
  }
  assert.ok(perturbErr > TOL.policyJsVsPyFloat32);

  console.log(
    `[PASS] #47 solo H48 Q8: exact payload match (3530B), --patch round-trip verified, ` +
    `JS-vs-PyQ8 maxErr=${maxJsVsQ8.toExponential(2)}, JS-vs-PyF32 maxErr=${maxJsVsFp.toFixed(6)}, ` +
    `negative control caught (perturb=${perturbErr.toFixed(4)})`
  );
}

// ---------------------------------------------------------------------------
// 3. Issue #57: WebGL shader compile & program link error reporting
// ---------------------------------------------------------------------------
function testIssue57WebGLDiagnostics() {
  // 3a: Valid shaders compile & link normally
  {
    const sb = loadPlayHtmlSandbox();
    const st = sb.play.getState();
    assert.equal(st.glReady, true);
    assert.equal(st.glFatalError, null);
    assert.equal(sb.getEl('glStatusOverlay').classList.contains('hidden'), true);
    assert.equal(sb.getRafStats().scheduled, 1);
    sb.gl._resetRenderCalls();
    assert.equal(sb.play.renderFrame(), true);
    assert.ok(sb.gl._stats.drawCalls > 0, 'Valid WebGL startup should issue draw calls');
  }

  // 3b: Bad vertex shader fails with compiler log & visible error overlay
  {
    const vLog = "ERROR: 0:12: 'broken_vert' : undeclared identifier";
    const sb = loadPlayHtmlSandbox({ glOpts: { failVertexCompile: true, vertexLog: vLog } });
    const st = sb.play.getState();
    assert.equal(st.glReady, false);
    assert.ok(st.glFatalError && st.glFatalError.includes(vLog), 'glFatalError must include vertex compiler log');
    assert.equal(sb.getEl('glStatusOverlay').classList.contains('hidden'), false, 'Overlay must be visible on VS failure');
    assert.equal(sb.getEl('glStatusDetail').classList.contains('hidden'), false);
    assert.ok(sb.getEl('glStatusDetail').textContent.includes(vLog));
    assert.ok(sb.logs.error.some((m) => m.includes(vLog)), 'console.error must log vertex compiler log');
    assert.equal(sb.getRafStats().scheduled, 0, 'Render loop must not start on VS compile failure');
    sb.gl._resetRenderCalls();
    assert.equal(sb.play.renderFrame(), false);
    assert.equal(sb.gl._stats.drawCalls, 0);
  }

  // 3c: Bad fragment shader fails with compiler log & visible error overlay
  {
    const fLog = 'ERROR: 0:9: syntax error in fragment shader';
    const sb = loadPlayHtmlSandbox({ glOpts: { failFragmentCompile: true, fragmentLog: fLog } });
    const st = sb.play.getState();
    assert.equal(st.glReady, false);
    assert.ok(st.glFatalError && st.glFatalError.includes(fLog));
    assert.equal(sb.getEl('glStatusOverlay').classList.contains('hidden'), false, 'Overlay must be visible on FS failure');
    assert.ok(sb.getEl('glStatusDetail').textContent.includes(fLog));
    assert.ok(sb.logs.error.some((m) => m.includes(fLog)));
    assert.equal(sb.getRafStats().scheduled, 0);
    sb.gl._resetRenderCalls();
    assert.equal(sb.play.renderFrame(), false);
    assert.equal(sb.gl._stats.drawCalls, 0);
  }

  // 3d: Program link failure reports getProgramInfoLog & visible error overlay
  {
    const lLog = 'ERROR: varying vCol type mismatch during link';
    const sb = loadPlayHtmlSandbox({ glOpts: { failLink: true, linkLog: lLog } });
    const st = sb.play.getState();
    assert.equal(st.glReady, false);
    assert.ok(st.glFatalError && st.glFatalError.includes(lLog));
    assert.equal(sb.getEl('glStatusOverlay').classList.contains('hidden'), false, 'Overlay must be visible on link failure');
    assert.ok(sb.getEl('glStatusDetail').textContent.includes(lLog));
    assert.ok(sb.logs.error.some((m) => m.includes(lLog)));
    assert.equal(sb.getRafStats().scheduled, 0);
    sb.gl._resetRenderCalls();
    assert.equal(sb.play.renderFrame(), false);
    assert.equal(sb.gl._stats.drawCalls, 0);
  }

  // 3e: Missing WebGL context fails gracefully with visible overlay
  {
    const sb = loadPlayHtmlSandbox({ nullWebGL: true });
    const st = sb.play.getState();
    assert.equal(st.glReady, false);
    assert.equal(sb.getEl('glStatusOverlay').classList.contains('hidden'), false);
    assert.ok(sb.logs.error.some((m) => m.includes('WebGL1 context unavailable')));
    assert.equal(sb.getRafStats().scheduled, 0);
  }

  console.log('[PASS] #57 WebGL diagnostics: valid pass, VS fail, FS fail, link fail, and null-context all verified');
}

// ---------------------------------------------------------------------------
// 4. Issue #62: WebGL context loss & restoration
// ---------------------------------------------------------------------------
function testIssue62ContextLossRestore() {
  const sb = loadPlayHtmlSandbox();
  assert.equal(sb.play.getState().glReady, true);
  assert.equal(sb.play.getState().glContextLost, false);
  const initPrograms = sb.gl._stats.createProgramCount;
  const initBuffers = sb.gl._stats.createBufferCount;
  const initBufferData = sb.gl._stats.bufferDataCount;

  // Render one normal frame
  sb.gl._resetRenderCalls();
  assert.equal(sb.play.renderFrame(), true);
  assert.ok(sb.gl._stats.drawCalls > 0);

  // Dispatch synthetic webglcontextlost
  sb.gl._setLost(true);
  const lostEv = makeSyntheticEvent('webglcontextlost');
  sb.canvas.dispatchEvent(lostEv);

  assert.equal(lostEv.defaultPrevented, true, 'webglcontextlost handler must call e.preventDefault()');
  assert.equal(sb.play.getState().glContextLost, true);
  assert.equal(sb.play.getState().glReady, false);
  assert.equal(sb.play.getState().rafId, 0);
  assert.equal(sb.getRafStats().pending, 0, 'Pending animation frame must be canceled on context loss');
  assert.equal(sb.getEl('glStatusOverlay').classList.contains('hidden'), false, 'Overlay must be visible while context is lost');
  assert.match(sb.getEl('glStatusTitle').textContent, /Context Was Lost/i);
  assert.ok(sb.logs.warn.some((m) => m.includes('WebGL context lost')));

  // Verify no GL calls happen while lost
  sb.gl._resetRenderCalls();
  const scheduledBeforeLostTick = sb.getRafStats().scheduled;
  assert.equal(sb.play.renderFrame(), false);
  sb.advanceMs(33);
  sb.play.loop(1033);
  assert.equal(sb.gl._stats.renderCalls, 0, 'No WebGL calls should be issued against a lost context');
  assert.equal(sb.getRafStats().scheduled, scheduledBeforeLostTick, 'Loop must not reschedule while context is lost');

  // Dispatch synthetic webglcontextrestored
  sb.gl._setLost(false);
  const restEv = makeSyntheticEvent('webglcontextrestored');
  sb.canvas.dispatchEvent(restEv);

  assert.equal(sb.play.getState().glContextLost, false);
  assert.equal(sb.play.getState().glReady, true);
  assert.equal(sb.getEl('glStatusOverlay').classList.contains('hidden'), true, 'Overlay must hide after context restore');
  assert.equal(sb.gl._stats.createProgramCount, initPrograms + 1, 'Shader program must be rebuilt on restore');
  assert.equal(sb.gl._stats.linkProgramCount, initPrograms + 1, 'Shader program must be re-linked on restore');
  assert.ok(sb.gl._stats.createBufferCount >= initBuffers * 2, 'Mesh and terrain buffers must be rebuilt on restore');
  assert.ok(sb.gl._stats.bufferDataCount > initBufferData, 'Terrain & mesh buffers must be re-uploaded on restore');
  assert.equal(sb.getRafStats().pending, 1, 'Animation loop must resume after restore');

  // Verify resumed frame renders normally
  sb.gl._resetRenderCalls();
  sb.advanceMs(33);
  assert.equal(sb.runNextRaf(), true);
  assert.ok(sb.gl._stats.drawCalls > 0, 'Resumed render loop must issue draw calls after restore');

  console.log(
    `[PASS] #62 WebGL context loss/restore: preventDefault=true, paused on loss (0 GL calls), ` +
    `rebuilt program & ${sb.gl._stats.createBufferCount - initBuffers} buffers on restore, resumed cleanly`
  );
}

// ---------------------------------------------------------------------------
// 5. Issue #68: Browser play.html terrain physics parity vs Nimony core/sim
// ---------------------------------------------------------------------------
function runNimonyPhysicsRef() {
  const nimonyBin = fs.existsSync('/home/antigravity/nimony/bin/nimony')
    ? '/home/antigravity/nimony/bin/nimony'
    : 'nimony';
  const needBuild = !fs.existsSync(PHYS_REF_BIN) ||
    fs.statSync(PHYS_REF_SRC).mtimeMs > fs.statSync(PHYS_REF_BIN).mtimeMs ||
    fs.statSync(path.join(REPO_ROOT, 'src', 'game', 'sim', 'tank3d_core.nim')).mtimeMs > fs.statSync(PHYS_REF_BIN).mtimeMs ||
    fs.statSync(path.join(REPO_ROOT, 'src', 'game', 'sim', 'client_sim.nim')).mtimeMs > fs.statSync(PHYS_REF_BIN).mtimeMs;
  if (needBuild) {
    fs.mkdirSync(path.join(REPO_ROOT, 'build'), { recursive: true });
    execFileSync(
      nimonyBin,
      ['c', '--opt:speed', '--nimcache:build/nc_play_phys_ref', '-p:src', '-p:.', `-o:${PHYS_REF_BIN}`, PHYS_REF_SRC],
      { cwd: REPO_ROOT, stdio: ['ignore', 'pipe', 'pipe'] }
    );
  }
  const out = execFileSync(PHYS_REF_BIN, [], { cwd: REPO_ROOT, encoding: 'utf8', maxBuffer: 32 * 1024 * 1024 });
  return JSON.parse(out);
}

function runJsPhysicsScenarios(sb) {
  const P = sb.play;

  // Scenario 1: flat_soil + standard circuit probes
  const flatG = P.createSoilGrid();
  for (let i = 0; i < P.GridCells; i++) {
    flatG.height[i] = 2.0;
    flatG.baseHeight[i] = 2.0;
    flatG.softness[i] = 0.65;
    flatG.rutDepth[i] = 0.0;
  }
  const flatTk = P.createTank(flatG, 32.2, 24.3, 0);
  const flatStats = { carvedTotal: 0, maxRut: 0 };
  for (let s = 0; s < 30; s++) {
    P.stepTank3D(flatG, flatTk, 0.0, 0.0, 1.0, false, flatStats, null);
  }
  const circG = P.createSoilGrid();
  P.initCircuit(circG, () => 0.5, 0);
  const flatProbeCoords = [
    [32.0, 24.0], [50.25, 24.75], [13.4, 23.6], [30.5, 8.8],
    [48.0, 11.5], [17.3, 36.2], [0.1, 0.1], [63.5, 47.5],
  ];
  const flatProbes = flatProbeCoords.map(([x, z]) => P.sampleSoil(circG, x, z));

  // Scenario 2: repeated_rut_berm
  const rutG = P.createSoilGrid();
  P.initCircuit(rutG, () => 0.5, 0);
  const rutStats = { carvedTotal: 0, maxRut: 0 };
  for (let p = 0; p < 20; p++) {
    const s = P.sampleSoil(rutG, 50.0, 24.0);
    const sx = (p & 1) === 0 ? 0.0 : 0.7;
    const sz = (p & 1) === 0 ? 1.0 : 0.7;
    P.carveMultiPassRut(rutG, 50.0, 24.0, 9000.0 + p * 450.0, 0.5 + p * 0.35, s.soft, sx, sz, rutStats);
  }
  for (let p = 0; p < 10; p++) {
    const s = P.sampleSoil(rutG, 50.0, 24.0);
    P.carveMultiPassRut(rutG, 50.0, 24.0, 18000.0, 8.0, s.soft, 0.1, 0.1, rutStats);
  }
  for (let p = 0; p < 10; p++) {
    const s = P.sampleSoil(rutG, 32.0, 11.5);
    P.carveMultiPassRut(rutG, 32.0, 11.5, 12000.0, 3.5, s.soft, -0.8, 0.0, rutStats);
  }

  // Scenario 3: cratering
  const crG = P.createSoilGrid();
  P.initCircuit(crG, () => 0.5, 0);
  const crStats = { carvedTotal: 0, maxRut: 0 };
  P.blastCrater(crG, 48.25, 11.75, crStats);
  P.blastCrater(crG, 50.4, 24.6, crStats);
  P.blastCrater(crG, 48.6, 12.1, crStats);
  const crProbes = [[48.25, 11.75], [48.6, 12.1], [51.2, 11.75], [50.4, 27.6]].map(([x, z]) => P.sampleSoil(crG, x, z));

  // Scenario 4: belly_contact
  const bellyG = P.createSoilGrid();
  for (let i = 0; i < P.GridCells; i++) {
    bellyG.height[i] = 2.0;
    bellyG.baseHeight[i] = 2.0;
    bellyG.softness[i] = 0.80;
    bellyG.rutDepth[i] = 0.0;
  }
  const bellyTk = P.createTank(bellyG, 32.0, 24.0, 0);
  bellyTk.pos.y = 2.0 + 0.20;
  const bellyStats = { carvedTotal: 0, maxRut: 0 };
  P.stepTank3D(bellyG, bellyTk, 0.8, 0.6, 1.0, false, bellyStats, null);
  const bellyStep1 = structuredClone(bellyTk);
  for (let s = 1; s < 25; s++) {
    P.stepTank3D(bellyG, bellyTk, 0.8, 0.6, 1.0, false, bellyStats, null);
  }

  // Scenario 5: multi_step_drive (60 ticks matching client_sim.stepClientWorld)
  const drvG = P.createSoilGrid();
  P.initCircuit(drvG, () => 0.5, 0);
  const drvStats = { carvedTotal: 0, maxRut: 0 };
  const t0 = P.createTank(drvG, 30.5, 8.8, 0);
  const t1 = P.createTank(drvG, 29.5, 12.8, 0);
  const drvShells = [];
  P.setSim(drvG, drvStats, t0, t1, drvShells);

  const scripted = (tick, slot) => {
    if (tick < 20) {
      return slot === 0
        ? { l: 0.9, r: 0.7, aim: 0.0, fire: tick === 5 }
        : { l: 0.75, r: 0.85, aim: 0.15, fire: tick === 12 };
    }
    if (tick < 40) {
      return slot === 0
        ? { l: 0.85, r: 0.35, aim: -0.2, fire: false }
        : { l: 0.8, r: 0.6, aim: 0.0, fire: false };
    }
    return slot === 0
      ? { l: -0.5, r: 0.8, aim: 0.3, fire: false }
      : { l: 0.9, r: 0.9, aim: -0.1, fire: false };
  };

  for (let tick = 0; tick < 60; tick++) {
    const tanks = [t0, t1];
    for (let slot = 0; slot < 2; slot++) {
      const tk = tanks[slot];
      const inp = scripted(tick, slot);
      P.stepTank3D(drvG, tk, inp.l, inp.r, 1.0, false, drvStats, null);
      const dYaw = P.angleDiff(inp.aim, tk.turretYaw);
      tk.turretYaw += Math.max(-3.2 * P.Dt, Math.min(3.2 * P.Dt, dYaw));
      if (tk.fireCd > 0) tk.fireCd--;
      if (inp.fire && tk.fireCd === 0) {
        P.fireTankShell(tk, slot);
      }
      const cp = tk.gateIdx % 6;
      const gx = P.Checkpoints[cp][0] - tk.pos.x;
      const gz = P.Checkpoints[cp][1] - tk.pos.z;
      if (gx * gx + gz * gz < 6.2 * 6.2) tk.gateIdx++;
    }
    P.resolveTankCollision(t0, t1);
    for (let i = drvShells.length - 1; i >= 0; i--) {
      const sh = drvShells[i];
      sh.vel.y -= 14.5 * P.Dt;
      sh.pos = P.vAdd(sh.pos, P.vMul(sh.vel, P.Dt));
      sh.life -= P.Dt;
      if (sh.pos.x < 1 || sh.pos.x > P.GridW - 2 || sh.pos.z < 1 || sh.pos.z > P.GridD - 2 || sh.life <= 0) {
        drvShells.splice(i, 1);
        continue;
      }
      const groundH = P.sampleSoil(drvG, sh.pos.x, sh.pos.z).h;
      let hit = sh.pos.y <= groundH + 0.1;
      for (let ti = 0; ti < 2; ti++) {
        const tk = tanks[ti];
        if (sh.owner !== ti && Math.hypot(sh.pos.x - tk.pos.x, sh.pos.z - tk.pos.z) < 2.4 && Math.abs(sh.pos.y - tk.pos.y) < 1.8) {
          hit = true;
        }
      }
      if (hit) {
        P.blastCrater(drvG, sh.pos.x, sh.pos.z, drvStats);
        for (const tk of tanks) {
          const dx = tk.pos.x - sh.pos.x;
          const dz = tk.pos.z - sh.pos.z;
          const dist = Math.hypot(dx, dz);
          if (dist < 6.5) {
            const k = (1.0 - dist / 6.5) * 4.8;
            const inv = dist > 0.2 ? 1.0 / dist : 0;
            tk.vel.x += dx * inv * k;
            tk.vel.z += dz * inv * k;
            tk.vel.y += k * 0.65;
          }
        }
        drvShells.splice(i, 1);
      }
    }
  }

  return {
    flat_soil: { tank: flatTk, carvedTotal: flatStats.carvedTotal, maxRut: flatStats.maxRut, probes: flatProbes },
    repeated_rut_berm: {
      carvedTotal: rutStats.carvedTotal, maxRut: rutStats.maxRut,
      height: Array.from(rutG.height), rutDepth: Array.from(rutG.rutDepth), softness: Array.from(rutG.softness),
    },
    cratering: {
      carvedTotal: crStats.carvedTotal, maxRut: crStats.maxRut, probes: crProbes,
      height: Array.from(crG.height), rutDepth: Array.from(crG.rutDepth), softness: Array.from(crG.softness),
    },
    belly_contact: {
      step1: bellyStep1, step25: bellyTk,
      carvedTotal: bellyStats.carvedTotal, maxRut: bellyStats.maxRut,
    },
    multi_step_drive: {
      tanks: [t0, t1],
      carvedTotal: drvStats.carvedTotal, maxRut: drvStats.maxRut,
      obs0: Array.from(P.buildObs(drvG, t0)),
      duelObs1: Array.from(P.buildDuelObs(drvG, t1, t0, drvShells, 1)),
      height: Array.from(drvG.height), rutDepth: Array.from(drvG.rutDepth), softness: Array.from(drvG.softness),
    },
  };
}

function assertPhysicsParity(jsRes, nimRef) {
  const summary = {};

  // 1. flat_soil
  {
    const a = jsRes.flat_soil, b = nimRef.flat_soil;
    let probeMax = 0;
    for (let i = 0; i < b.probes.length; i++) {
      probeMax = Math.max(
        probeMax,
        Math.abs(a.probes[i].h - b.probes[i].h),
        Math.abs(a.probes[i].soft - b.probes[i].soft),
        Math.abs(a.probes[i].rut - b.probes[i].rut),
        maxVec3Diff(a.probes[i].n, b.probes[i].n)
      );
    }
    const posErr = maxVec3Diff(a.tank.pos, b.tank.pos);
    const velErr = maxVec3Diff(a.tank.vel, b.tank.vel);
    const qErr = maxQuatDiff(a.tank.q, b.tank.q);
    assert.ok(probeMax <= TOL.soilSample, `flat_soil probe err ${probeMax} > ${TOL.soilSample}`);
    assert.ok(posErr <= TOL.tankPosShort, `flat_soil pos err ${posErr} > ${TOL.tankPosShort}`);
    assert.ok(velErr <= TOL.tankVelShort, `flat_soil vel err ${velErr} > ${TOL.tankVelShort}`);
    assert.ok(qErr <= TOL.tankQuatShort, `flat_soil quat err ${qErr} > ${TOL.tankQuatShort}`);
    summary.flat_soil = { probeMax, posErr, velErr, qErr };
  }

  // 2. repeated_rut_berm
  {
    const a = jsRes.repeated_rut_berm, b = nimRef.repeated_rut_berm;
    const hErr = maxArrDiff(a.height, b.height);
    const rErr = maxArrDiff(a.rutDepth, b.rutDepth);
    const sErr = maxArrDiff(a.softness, b.softness);
    const cErr = Math.abs(a.carvedTotal - b.carvedTotal);
    const mErr = Math.abs(a.maxRut - b.maxRut);
    assert.ok(hErr <= TOL.gridHeight, `rut height err ${hErr} > ${TOL.gridHeight}`);
    assert.ok(rErr <= TOL.gridRut, `rut rutDepth err ${rErr} > ${TOL.gridRut}`);
    assert.ok(sErr <= TOL.gridSoftness, `rut softness err ${sErr} > ${TOL.gridSoftness}`);
    assert.ok(cErr <= 5e-4, `rut carvedTotal err ${cErr} > 5e-4`);
    assert.ok(mErr <= TOL.gridRut, `rut maxRut err ${mErr} > ${TOL.gridRut}`);
    summary.repeated_rut_berm = { hErr, rErr, sErr, cErr, mErr };
  }

  // 3. cratering
  {
    const a = jsRes.cratering, b = nimRef.cratering;
    const hErr = maxArrDiff(a.height, b.height);
    const rErr = maxArrDiff(a.rutDepth, b.rutDepth);
    const sErr = maxArrDiff(a.softness, b.softness);
    const cErr = Math.abs(a.carvedTotal - b.carvedTotal);
    let probeMax = 0;
    for (let i = 0; i < b.probes.length; i++) {
      probeMax = Math.max(
        probeMax,
        Math.abs(a.probes[i].h - b.probes[i].h),
        Math.abs(a.probes[i].soft - b.probes[i].soft),
        Math.abs(a.probes[i].rut - b.probes[i].rut),
        maxVec3Diff(a.probes[i].n, b.probes[i].n)
      );
    }
    assert.ok(hErr <= TOL.gridHeight, `crater height err ${hErr} > ${TOL.gridHeight}`);
    assert.ok(rErr <= TOL.gridRut, `crater rutDepth err ${rErr} > ${TOL.gridRut}`);
    assert.ok(sErr <= TOL.gridSoftness, `crater softness err ${sErr} > ${TOL.gridSoftness}`);
    assert.ok(cErr <= 5e-4, `crater carvedTotal err ${cErr} > 5e-4`);
    assert.ok(probeMax <= TOL.gridHeight, `crater probe err ${probeMax} > ${TOL.gridHeight}`);
    summary.cratering = { hErr, rErr, sErr, cErr, probeMax };
  }

  // 4. belly_contact
  {
    const a = jsRes.belly_contact, b = nimRef.belly_contact;
    assert.ok(b.step1.bellyDrag > 0.2, `belly_contact scenario must exercise bellyDrag > 0.2 (got ${b.step1.bellyDrag})`);
    const b1Err = Math.abs(a.step1.bellyDrag - b.step1.bellyDrag);
    const pos1Err = maxVec3Diff(a.step1.pos, b.step1.pos);
    const vel1Err = maxVec3Diff(a.step1.vel, b.step1.vel);
    const pos25Err = maxVec3Diff(a.step25.pos, b.step25.pos);
    const vel25Err = maxVec3Diff(a.step25.vel, b.step25.vel);
    assert.ok(b1Err <= TOL.soilSample, `belly step1 drag err ${b1Err} > ${TOL.soilSample}`);
    assert.ok(pos1Err <= TOL.tankPosShort, `belly step1 pos err ${pos1Err} > ${TOL.tankPosShort}`);
    assert.ok(vel1Err <= TOL.tankVelShort, `belly step1 vel err ${vel1Err} > ${TOL.tankVelShort}`);
    assert.ok(pos25Err <= TOL.tankPosShort, `belly step25 pos err ${pos25Err} > ${TOL.tankPosShort}`);
    assert.ok(vel25Err <= TOL.tankVelShort, `belly step25 vel err ${vel25Err} > ${TOL.tankVelShort}`);
    summary.belly_contact = { b1Err, pos1Err, vel1Err, pos25Err, vel25Err };
  }

  // 5. multi_step_drive
  {
    const a = jsRes.multi_step_drive, b = nimRef.multi_step_drive;
    let posErr = 0, velErr = 0, qErr = 0, yawErr = 0;
    for (let i = 0; i < 2; i++) {
      const jt = a.tanks[i];
      const nt = b.tanks[i].tank;
      posErr = Math.max(posErr, maxVec3Diff(jt.pos, nt.pos));
      velErr = Math.max(velErr, maxVec3Diff(jt.vel, nt.vel));
      qErr = Math.max(qErr, maxQuatDiff(jt.q, nt.q));
      yawErr = Math.max(yawErr, Math.abs(jt.turretYaw - b.tanks[i].turretYaw));
      assert.equal(jt.fireCd, b.tanks[i].fireCd, `tank[${i}] fireCd mismatch`);
      assert.equal(jt.gateIdx, b.tanks[i].gateIdx, `tank[${i}] gateIdx mismatch`);
      assert.equal(jt.flipped, nt.flipped, `tank[${i}] flipped mismatch`);
    }
    const hErr = maxArrDiff(a.height, b.height);
    const rErr = maxArrDiff(a.rutDepth, b.rutDepth);
    const cErr = Math.abs(a.carvedTotal - b.carvedTotal);
    const obs0Err = maxArrDiff(a.obs0, b.obs0);
    const duelObs1Err = maxArrDiff(a.duelObs1, b.duelObs1);
    assert.ok(posErr <= TOL.multiDrivePos, `multi_step pos err ${posErr} > ${TOL.multiDrivePos}`);
    assert.ok(velErr <= TOL.multiDriveVel, `multi_step vel err ${velErr} > ${TOL.multiDriveVel}`);
    assert.ok(qErr <= TOL.multiDriveQuat, `multi_step quat err ${qErr} > ${TOL.multiDriveQuat}`);
    assert.ok(yawErr <= 1e-4, `multi_step turretYaw err ${yawErr} > 1e-4`);
    assert.ok(hErr <= TOL.multiDriveGrid, `multi_step grid height err ${hErr} > ${TOL.multiDriveGrid}`);
    assert.ok(rErr <= TOL.multiDriveGrid, `multi_step grid rut err ${rErr} > ${TOL.multiDriveGrid}`);
    assert.ok(cErr <= TOL.multiDriveCarved, `multi_step carvedTotal err ${cErr} > ${TOL.multiDriveCarved}`);
    assert.ok(obs0Err <= TOL.multiDriveObs, `multi_step obs0 err ${obs0Err} > ${TOL.multiDriveObs}`);
    assert.ok(duelObs1Err <= TOL.multiDriveObs, `multi_step duelObs1 err ${duelObs1Err} > ${TOL.multiDriveObs}`);
    summary.multi_step_drive = { posErr, velErr, qErr, hErr, rErr, cErr, obs0Err, duelObs1Err };
  }

  return summary;
}

function testIssue68PhysicsParity() {
  const nimRef = runNimonyPhysicsRef();
  const sb = loadPlayHtmlSandbox();
  const jsRes = runJsPhysicsScenarios(sb);
  const summary = assertPhysicsParity(jsRes, nimRef);

  // Negative controls: single-side drift in compaction, crater depth/rim, or body contact MUST fail
  const negControls = [
    {
      name: 'compaction_sinkage_rate',
      mutate: (src) => {
        const out = src.replace('churnBoost * 0.024;', 'churnBoost * 0.030;');
        assert.notEqual(out, src, 'Failed to locate compaction sinkage rate for negative control');
        return out;
      },
    },
    {
      name: 'crater_depth_scale',
      mutate: (src) => {
        const out = src.replace('k * k * 0.75', 'k * k * 0.95');
        assert.notEqual(out, src, 'Failed to locate crater depth scale for negative control');
        return out;
      },
    },
    {
      name: 'crater_rim_height',
      mutate: (src) => {
        const out = src.replace('Math.sin(t * Math.PI) * 0.24;', 'Math.sin(t * Math.PI) * 0.34;');
        assert.notEqual(out, src, 'Failed to locate crater rim formula for negative control');
        return out;
      },
    },
    {
      name: 'belly_contact_lift',
      mutate: (src) => {
        const out = src.replace('bellyPen * 16000.0', 'bellyPen * 22000.0');
        assert.notEqual(out, src, 'Failed to locate belly contact lift for negative control');
        return out;
      },
    },
  ];

  for (const nc of negControls) {
    const sbNeg = loadPlayHtmlSandbox({ transformScript: nc.mutate });
    const negRes = runJsPhysicsScenarios(sbNeg);
    let caught = false;
    try {
      assertPhysicsParity(negRes, nimRef);
    } catch {
      caught = true;
    }
    assert.equal(caught, true, `#68 negative control '${nc.name}' was NOT caught by parity check`);
  }

  console.log('[PASS] #68 physics parity vs Nimony tank3d_core/client_sim:');
  console.log(`  flat_soil:         probeMax=${summary.flat_soil.probeMax.toExponential(2)} posErr=${summary.flat_soil.posErr.toExponential(2)} velErr=${summary.flat_soil.velErr.toExponential(2)}`);
  console.log(`  repeated_rut_berm: hErr=${summary.repeated_rut_berm.hErr.toExponential(2)} rErr=${summary.repeated_rut_berm.rErr.toExponential(2)} sErr=${summary.repeated_rut_berm.sErr.toExponential(2)} cErr=${summary.repeated_rut_berm.cErr.toExponential(2)}`);
  console.log(`  cratering:         hErr=${summary.cratering.hErr.toExponential(2)} rErr=${summary.cratering.rErr.toExponential(2)} sErr=${summary.cratering.sErr.toExponential(2)} cErr=${summary.cratering.cErr.toExponential(2)}`);
  console.log(`  belly_contact:     belly1Err=${summary.belly_contact.b1Err.toExponential(2)} pos25Err=${summary.belly_contact.pos25Err.toExponential(2)} vel25Err=${summary.belly_contact.vel25Err.toExponential(2)}`);
  console.log(`  multi_step_drive:  posErr=${summary.multi_step_drive.posErr.toExponential(2)} velErr=${summary.multi_step_drive.velErr.toExponential(2)} hErr=${summary.multi_step_drive.hErr.toExponential(2)} obs0Err=${summary.multi_step_drive.obs0Err.toExponential(2)} duelObs1Err=${summary.multi_step_drive.duelObs1Err.toExponential(2)}`);
  console.log('  negative controls: compaction_sinkage_rate, crater_depth_scale, crater_rim_height, belly_contact_lift all CAUGHT');
}

function main() {
  testOfflineInvariant();
  testIssue34DuelPolicy();
  testIssue47SoloH48Policy();
  testIssue57WebGLDiagnostics();
  testIssue62ContextLossRestore();
  testIssue68PhysicsParity();
  console.log('ALL play.html CHECKS PASSED (#34, #47, #57, #62, #68)');
}

main();
