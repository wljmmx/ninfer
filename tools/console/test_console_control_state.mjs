// DOM/JS contract test for the console's engine-reported recipe / hot-set / WDDM state.
// It evaluates the same state-adoption functions the page runs, with a small DOM stub.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const html = fs.readFileSync(path.join(here, 'console.html'), 'utf8');

// The new state panel and the startup-env controls must be part of the page, not a side document.
for (const id of ['ctrlStateCard', 's-recipe-state', 's-recipe-gate', 's-recipe-unified',
  's-recipe-dynamic', 's-recipe-mtp', 's-variant', 's-family', 's-profile',
  's-r-modes', 's-geom', 's-autosafe', 's-recipe-loop', 's-restart', 's-r-live',
  's-hs-phase', 's-hs-policy', 's-hs-key', 's-hs-cov', 's-hs-low', 's-hs-gen', 's-hs-last',
  's-hs-profile', 's-hs-reason', 's-hs-pending', 's-hs-applied', 's-hs-lock',
  's-hs-profiles-count', 'hsProfileSelect', 'hsResult', 's-loop-active', 's-loop-cap', 's-loop-avail',
  's-wddm', 's-wddm-free', 's-wddm-shrink', 's-ctl-modes', 's-ctl-detail',
  's-env-sum', 's-startup-env']) {
  assert.match(html, new RegExp(`id="${id}"`), `missing state element ${id}`);
}
// Strata R1/R2 hot-set policy + prefill host staging rows (engine-reported recipe.hot_set
// sub-objects) must be part of the Hot-set state card, with stable ids.
const STRATA_IDS = ['s-strata-mode', 's-strata-config', 's-strata-heat', 's-strata-round',
  's-strata-candidates', 's-strata-swaps', 's-strata-budget', 's-strata-cooldown',
  's-strata-prompt', 's-strata-prefetch', 's-strata-ring', 's-strata-prediction', 's-strata-upload',
  's-strata-last', 's-strata-fallback'];
const STAGING_IDS = ['s-staging-env', 's-staging-status', 's-staging-arena',
  's-staging-copies', 's-staging-budget', 's-staging-reason'];
for (const id of [...STRATA_IDS, ...STAGING_IDS])
  assert.match(html, new RegExp(`id="${id}"`), `missing strata/staging state element ${id}`);
for (const id of ['lRecipeGate', 'lHsAdaptive', 'lHsPolicy', 'lHsBucket', 'lHsProfile', 'lWddm', 'lUseTuned'])
  assert.match(html, new RegExp(`id="${id}"`), `missing startup env control ${id}`);
assert.doesNotMatch(html, /id="lNoTuned"/, 'old disable-preset checkbox must be replaced by opt-in');
assert.doesNotMatch(html, /id="lUseTuned"[^>]*checked/, 'legacy tuned preset must be opt-in, not checked by default');
for (const knob of ['NINFER_EXPERT_PROFILE_ADAPTIVE', 'NINFER_EXPERT_PROFILE_POLICY',
  'NINFER_EXPERT_PROFILE_BUCKET', 'NINFER_EXPERT_PROFILE', 'NINFER_WDDM_GOVERNOR',
  'NINFER_CONSOLE_TUNED', 'NINFER_CONTROLLER_RECIPE'])
  assert.match(html, new RegExp(knob), `startup env knob ${knob} is not named in the page`);
// Unified recipe gate is a three-state control, auto (env unset) by default; legacy is off by
// default and only a manual rollback. Legacy is forced exclusive with the unified recipe.
const recipeGateSelect = html.slice(html.indexOf('<select id="lRecipeGate"'),
  html.indexOf('</select>', html.indexOf('<select id="lRecipeGate"')));
assert.match(recipeGateSelect, /<option value="" selected>/);
assert.match(recipeGateSelect, /<option value="1">[^<]*NINFER_CONTROLLER_RECIPE=1/);
assert.match(recipeGateSelect, /<option value="0">[^<]*NINFER_CONTROLLER_RECIPE=0/);
assert.match(html, /id="lUseTuned"[^>]*>[^<]*Legacy[^<]*NINFER_CONSOLE_TUNED=1/);
assert.match(html, /env\['NINFER_CONSOLE_TUNED'\] = '1';[\s\S]*?env\['NINFER_CONTROLLER_RECIPE'\] = '0';/,
  'legacy preset must force the unified recipe gate off');
assert.match(html, /const FORM_SCHEMA = 2;/);
assert.match(html, /const currentSchema = o\.schema === FORM_SCHEMA;/);
assert.doesNotMatch(html, /L\('lUseTuned'\)\.checked = !!o\.lUseTuned/,
  'old unversioned localStorage lUseTuned=true must not auto-check legacy');
assert.match(html, /data-hs-btn="1"/, 'runtime hot-set buttons missing');
assert.match(html, /postHotSet\(\{adaptive:true\}\)/);
assert.match(html, /postHotSet\(\{policy:'auto'\}\)/);
assert.match(html, /postHotSet\(\{action:'relearn'\}\)/);
assert.match(html, /postHotSet\(\{action:'reprofile'\}\)/);
assert.match(html, /postHotSet\(\{action:'fallback'\}\)/);
assert.match(html, /\/api\/control\/hot_set/);
// Task-62 throughput semantics: 30 s primary / 5 s secondary labels + last-completed line.
assert.match(html, /生成 · 30 秒均值/);
assert.match(html, /预填充 · 30 秒均值/);
assert.match(html, /生成 · 5 秒均值/);
assert.match(html, /预填充 · 5 秒均值/);
assert.doesNotMatch(html, /id="f-last-req"/, 'last-completed moved to the model page');
assert.match(html, /id="i-last-req"/);
assert.match(html, /5 s band 1s min–max/);
// Task-63 console audit: remove stale "no runtime hot-set API" / old plan strip / old footer text;
// display CUDA Graph from /monitor info; task65 re-enabled vision-span reuse (no task64 limit copy).
assert.doesNotMatch(html, /后端没有运行时热集 API/);
assert.doesNotMatch(html, /当前阶段.*第 3 层/);
assert.doesNotMatch(html, /4801 2\.052284/);
assert.doesNotMatch(html, /带 = 采样 min–max/);
assert.match(html, /30 秒墙钟均值主口径/);
assert.match(html, /engine\.cuda_graph/);
assert.doesNotMatch(html, /image-span checkpoint 复用当前/);
assert.match(html, /视觉前缀复用默认开启/);
assert.match(html, /NINFER_VISION_PREFIX_REUSE=0/);
assert.match(html, /DFlash2 自动补 k12/);

// Information architecture: model-owned telemetry/controls live in the model pane; the fleet
// pane keeps global overview / instance matrix / GPU / alerts / global operations only.
const fleetStart = html.indexOf('<section id="pane-fleet">');
const instStart = html.indexOf('<section id="pane-inst" class="hidden">');
const footerStart = html.indexOf('<footer class="pagefoot">');
assert.ok(fleetStart > 0 && instStart > fleetStart && footerStart > instStart, 'two console panes');
const fleetHtml = html.slice(fleetStart, instStart);
const instHtml = html.slice(instStart, footerStart);
for (const id of ['ctrlStateCard', 's-recipe-state', 's-loop-active', 'hsProfileSelect',
  's-hs-phase', 'p-mode', 'p-graph', 'i-last-req', 'iRuntimeCard'])
  assert.match(instHtml, new RegExp(`id="${id}"`), `model-owned element ${id} missing from model pane`);
for (const id of [...STRATA_IDS, ...STAGING_IDS])
  assert.match(instHtml, new RegExp(`id="${id}"`), `strata/staging element ${id} missing from model pane`);
assert.match(instHtml, /Strata R1\/R2 热集策略（recipe\.hot_set\.strata）/);
assert.match(instHtml, /Prefill host staging（recipe\.hot_set\.staging）/);
const strataCardAt = instHtml.indexOf('id="strataCard"');
assert.ok(strataCardAt > instHtml.indexOf('id="ctrlStateCard"') &&
  strataCardAt < instHtml.indexOf('id="reqCount"'),
  'strata/staging card must sit right after the Hot-set state card in the model pane');
const strataCardHtml = instHtml.slice(strataCardAt, instHtml.indexOf('id="reqCount"'));
for (const id of [...STRATA_IDS, ...STAGING_IDS])
  assert.match(strataCardHtml, new RegExp(`id="${id}"`), `strata/staging element ${id} not in strataCard`);
// Runtime / concurrency panel (top row, beside TTFT/KV) and the reworked KV card: real runtime
// values + a single N/A line for the retired ExpertStream metrics.
for (const id of ['instTopGrid', 'i-rt-stamp', 'i-rt-state-active', 'i-rt-state-max', 'i-rt-ec',
  'i-rt-qsa', 'i-rt-free', 'i-rt-wddm', 'kv-dev', 'kv-host', 'kv-disk', 'i-legacy-na'])
  assert.match(instHtml, new RegExp(`id="${id}"`), `runtime element ${id} missing`);
// One concurrency view only: the old dynamic-resource / concurrency-slot card is merged into
// the single runtime-resource card and its duplicate KV/QSA/State/EC ids are gone.
for (const id of ['cacheKvCard', 'i-rt-slots', 'i-rt-slots-bar', 'i-rt-conc', 'i-rt-requests',
  'i-rt-wait', 'i-kv-qsa', 'i-kv-state', 'i-kv-ec'])
  assert.doesNotMatch(html, new RegExp(`id="${id}"`), `duplicate runtime element ${id} must be gone`);
for (const id of ['c-cover', 'c-cover-bar', 'c-miss', 'c-pub', 'c-spill', 'c-pfu',
  'i-static', 'i-nomiss', 'i-cap', 'i-fail'])
  assert.doesNotMatch(html, new RegExp(`id="${id}"`), `retired empty metric id ${id} must be gone`);
assert.match(instHtml, /<div class="grid g4" id="instTopGrid">/);
assert.match(html, /\.g4\{grid-template-columns:repeat\(4,1fr\)\}/);
assert.match(instHtml, /<h3>Decode /);
assert.match(instHtml, /<h3>Prefill /);
assert.match(instHtml, /<h3>TTFT<\/h3>/);
assert.match(instHtml, /<h3>Concurrency<\/h3>/);
assert.doesNotMatch(html, /id="i-kpi-free"/, 'VRAM must live in the runtime resources card, not as a top KPI');
assert.doesNotMatch(instHtml, /kpi-vram/, 'VRAM KPI card must be removed from the top row');
const rtCardAt = instHtml.indexOf('id="iRuntimeCard"');
assert.ok(rtCardAt > instHtml.indexOf('id="i-ttft"') &&
  rtCardAt < instHtml.indexOf('id="iLastCompletedCard"'),
  'dynamic resource card must sit beside TTFT/KV in the same top row');
assert.match(instHtml, /运行资源与缓存/);
assert.match(instHtml, /State 基础席位/);
assert.match(instHtml, /显存余量/);
assert.match(instHtml, /旧 ExpertStream 指标/);
// UI optimization contract (task UI): Chinese-first KPI hierarchy, service-unavailable banner,
// a dedicated hot-set summary card, and the raw engine fields folded into <details> diagnostics.
for (const id of ['instHeadCard', 'i-health-alert', 'i-kpi-running', 'i-kpi-running-sub',
  'i-kpi-running-bar', 'i-rt-free', 'i-mode-el', 'hotSetSummaryCard', 'h-kpi-stamp', 'h-kpi-gate',
  'h-kpi-state-tag', 'h-kpi-phase', 'h-kpi-coverage', 'h-kpi-swaps', 'h-kpi-lanes', 'h-kpi-round',
  'h-dec-prefetch', 'h-dec-source', 'h-dec-predring', 'h-dec-expertring', 'h-dec-otherrings',
  'h-staging-status', 'h-staging-detail', 'h-staging-usage', 'policyAdvancedCard',
  'otherMetricsCard', 'logCard'])
  assert.match(instHtml, new RegExp(`id="${id}"`), `UI optimization element ${id} missing`);
assert.match(instHtml, /<details class="card fold" id="ctrlStateCard">/,
  'raw recipe/hot-set/WDDM fields must be folded by default');
assert.match(instHtml, /<details class="card fold" id="strataCard">/,
  'raw Strata/staging fields must be folded by default');
assert.ok(instHtml.indexOf('id="hotSetSummaryCard"') < instHtml.indexOf('id="ctrlStateCard"'),
  'hot-set Chinese summary must precede the folded raw diagnostics');
assert.doesNotMatch(html, /id="i-dec-bar"/, 'fixed-denominator decode progress bar must be gone');
assert.doesNotMatch(html, /id="i-pre-bar"/, 'fixed-denominator prefill progress bar must be gone');
assert.match(html, /服务不可用<\/b>|服务不可用<\/span>/);
assert.match(html, /const OTHER_SERIES = \['ttft'\];/);
assert.match(html, /ENGINE\.runtime = \(j\.runtime && typeof j\.runtime === 'object'\) \? j\.runtime : null;/);
assert.match(html, /if \(typeof renderRuntimePanel === 'function'\) renderRuntimePanel\(ENGINE\.runtime\);/);
assert.match(html, /renderRuntimePanel\(ENGINE\.runtime \|\| null\);/);
for (const id of ['ctrlStateCard', 's-recipe-state', 'c-mode', 'c-feed', 'f-static', 'f-fail',
  'f-spill', 'f-miss', 'f-last-req'])
  assert.doesNotMatch(fleetHtml, new RegExp(`id="${id}"`), `model-owned element ${id} still on fleet pane`);
for (const id of ['fleetChart', 'fleetRows', 'alerts', 'gpu-power', 'f-dec', 'f-pre', 'lcStamp', 'launchCard'])
  assert.match(fleetHtml, new RegExp(`id="${id}"`), `global element ${id} missing from fleet pane`);
// The fleet chart is the global throughput view only; model/cache metrics belong to the model chart.
const fleetMetric = fleetHtml.slice(fleetHtml.indexOf('<select id="fleetMetric"'),
  fleetHtml.indexOf('</select>', fleetHtml.indexOf('<select id="fleetMetric"')));
assert.match(fleetMetric, /value="decode"/);
assert.match(fleetMetric, /value="prefill5"/);
assert.doesNotMatch(fleetMetric, /value="cover"|value="capt"|value="prefetch"|value="miss"/);
// Decode and prefill share one dual-axis throughput chart: left axis only decode/decode5,
// right axis only prefill/prefill5, each with its own scale. The other chart keeps OTHER_SERIES.
for (const id of ['instPerfChart', 'instPerfHover', 'instPerfLegend', 'instChart',
  'instDecRange', 'instPreRange', 'seriesPicker'])
  assert.match(instHtml, new RegExp(`id="${id}"`), `model chart element ${id} missing`);
for (const id of ['instDecChart', 'instPreChart', 'instDecHover', 'instPreHover',
  'instDecLegend', 'instPreLegend'])
  assert.doesNotMatch(html, new RegExp(`id="${id}"`), `old split chart id ${id} must be gone`);
assert.match(instHtml, /id="instPerfChart"[^>]*viewBox="0 0 920 240"[^>]*style="height:240px"/,
  'merged throughput chart must be compact');
assert.match(instHtml, /id="perfResourceGrid"/, 'performance chart and runtime resources share one row');
assert.match(html, /\.perf-res-grid\{[^}]*grid-template-columns:minmax\(0,1\.55fr\) minmax\(0,1fr\)/);
assert.match(instHtml, /id="instChart"[^>]*viewBox="0 0 920 200"[^>]*style="height:200px"/,
  'other-metrics chart must be shorter');
assert.match(html, /const OTHER_SERIES = \['ttft'\];/);
const drawStart = html.indexOf('function instSeriesFor(');
const drawEnd = html.indexOf('function toggleSeries(', drawStart);
assert.ok(drawStart > 0 && drawEnd > drawStart, 'dual-axis chart block must exist');
const drawBlock = html.slice(drawStart, drawEnd);
assert.match(drawBlock, /instSeriesMax\(dec, norm\)/, 'decode scale only from decode series');
assert.match(drawBlock, /instSeriesMax\(pre, norm\)/, 'prefill scale only from prefill series');
assert.match(drawBlock, /const perf = dec\.concat\(pre\);/);
assert.match(drawBlock, /for \(const s of dec\) s\.axis = 'L';/);
assert.match(drawBlock, /for \(const s of pre\) s\.axis = 'R';/);
const perfCallStart = drawBlock.indexOf("drawChart($('instPerfChart')");
const perfCallEnd = drawBlock.indexOf('});', perfCallStart);
assert.ok(perfCallStart > 0 && perfCallEnd > perfCallStart, 'dual-axis drawChart call must exist');
const perfCall = drawBlock.slice(perfCallStart, perfCallEnd + 3);
assert.match(perfCall, /height:240/);
assert.match(perfCall, /series: perf/);
assert.match(perfCall, /left:\{min:0, max:decMax/);
assert.match(perfCall, /rightAxis:\{min:0, max:preMax/);
const otherCallStart = drawBlock.indexOf("drawChart($('instChart')");
const otherCallEnd = drawBlock.indexOf('});', otherCallStart);
assert.ok(otherCallStart > 0 && otherCallEnd > otherCallStart, 'other-metrics drawChart call must exist');
const otherCall = drawBlock.slice(otherCallStart, otherCallEnd + 3);
assert.match(otherCall, /height:200/);
assert.match(otherCall, /series: oth/);
assert.match(drawBlock, /OTHER_SERIES\.map\(k => instSeriesFor\(inst, k, win, norm\)\)/);
const readme = fs.readFileSync(path.join(here, 'README.md'), 'utf8');
assert.match(readme, /Vision-span checkpoint reuse is re-enabled by default \(task65\)/);
assert.doesNotMatch(readme, /Vision-span checkpoint reuse is intentionally disabled \(task64\)/);

const start = html.indexOf('function engLoop()');
const end = html.indexOf('function freezeText(', start);
assert.ok(start > 0 && end > start, 'control-state JS block must exist');
const block = html.slice(start, end);

const els = new Map();
function el(id) {
  let e = els.get(id);
  if (!e) {
    e = { id, textContent: '', innerHTML: '', value: '', dataset: {}, style: {}, disabled: false };
    els.set(id, e);
  }
  return e;
}
globalThis.document = { getElementById: id => el(id) };
globalThis.MODES = { auto: { name: '自动' }, perf: { name: '性能优先' }, stable: { name: '稳定优先' } };
globalThis.modeKey = m => (m === 'performance' ? 'perf' : (m === 'stable' ? 'stable' : 'auto'));
globalThis.ctlMode = 'perf';
globalThis.engControl = () => globalThis.ENGINE.control || null;
let syncCalls = 0;
globalThis.syncModeButtons = () => { syncCalls++; };
globalThis.ENGINE = { info: {}, loop: null, recipe: null, controlStateAt: 0, controlStateError: '' };
globalThis.feedAdd = () => {};

const state = {
  ok: true,
  controller: {
    mode: 'stable', requested_mode: 'auto', live: true, mode_live: true, sequence: 3, detail: 'applied',
    freeze: { after: 4, reselect_after: 0, thaw_on_request: false, armed: true, frozen: false, banks: 120 },
    wddm_governor: { enabled: true, active: true, free_mib: 645.5, pool_shrinks: 2 },
  },
  recipe: {
    gate: 'on', default_enabled: false, enabled: true, applied: true, recognized: true,
    unified: true, variant: 'q4native',
    profile: 'q4native-262k-c4', family_policy: 'q4native-resident-262k',
    auto_safe: true, auto_safe_tier: 'near', auto_safe_heavy: true, auto_safe_free_mib: 22165.0,
    mtp_backend: false, dynamic: true,
    loop_runtime_requested: false, loop_capture_override: false,
    prefill_chunk: 4096, concurrency: 4, max_context: 262144,
    startup_mode: 'auto', active_mode: 'stable',
    live: { prefill_lane_quantum: 8, decode_turns_per_prefill: 3, prefill_decode_order: 'mixed-batch',
            freeze_after: 4, freeze_armed: true },
    restart_required: ['NINFER_PREFILL_KEEP_TAIL_CAPTURE'],
    startup_env_defaults: { NINFER_QSA_STREAM_SLOTS: '49152', NINFER_TIER_PLE: '1' },
    hot_set: {
      policy: 'dynamic', variant: 'q4native', bucket: '4k', kv_dtype: 'rk4v4', mode: 'auto',
      profile: '', key: 'q4native/4k/rk4v4/auto/dynamic', reason: 'learning',
      fallback: false, adaptive: true, phase: 'profiled', coverage: 0.9062,
      baseline_coverage: 0.80, confidence: 0.9301, low_windows: 1, generation: 2,
      switches: 1, route_samples: 1600, last_switch_ms: 1234,
      pending: false, pending_action: '', applied: 'idle',
      profiles: ['profiles/expert-profile-4k-rk4v4.bin', 'profiles/expert-profile-262k-rk4v4.bin'],
      env_locked: false, env_lock_reason: '',
    },
  },
  runtime: {
    configured_concurrency: 4, running_requests: 2, prefilling_requests: 1,
    decode_ready_requests: 1, waiting_requests: 1, available_concurrency_slots: 2,
    state_image_active_base_slots: 2, state_image_max_base_slots: 4,
    expert_pool_mib: 14000.0, qsa_stream_enabled: true, qsa_stream_slots: 49152,
    qsa_stream_window_blocks: 32, free_mib: 1234.5, wddm_active: true,
  },
  loop: { loaded: true, bypass: false, passes: 2, active_passes: 2, default_passes: 2,
          max_passes: 3, mode: 'auto', available_passes: [2, 3] },
};

globalThis.fetch = async (url) => {
  assert.equal(url, '/api/control/state');
  return { ok: true, status: 200, json: async () => state };
};

const hsButtons = [{ disabled: false }, { disabled: false }, { disabled: false }];
globalThis.document.querySelectorAll = sel => (sel === '[data-hs-btn]' ? hsButtons : []);

const { refreshLoopState, renderControlState, hotSetPhaseText, controlPct, postHotSet, applyHotSetProfile,
  rateBasisText, rateCompactText, lastCompletedText, engineCudaGraphFromInfo, engineSpecBackendFromInfo,
  engineGraphDisplayFromInfo } =
  new Function(block + '; return { refreshLoopState, renderControlState, hotSetPhaseText, controlPct, postHotSet, applyHotSetProfile, rateBasisText, rateCompactText, lastCompletedText, engineCudaGraphFromInfo, engineSpecBackendFromInfo, engineGraphDisplayFromInfo };')();

await refreshLoopState();
assert.equal(globalThis.ctlMode, 'auto', 'mode button must follow requested_mode, not WDDM effective mode');
assert.ok(syncCalls >= 1);
assert.equal(globalThis.ENGINE.runtime.available_concurrency_slots, 2, 'control-state poll binds runtime');
assert.equal(globalThis.ENGINE.runtime.state_image_max_base_slots, 4);
assert.equal(el('s-recipe-gate').textContent, 'gate=on');
assert.equal(el('s-recipe-state').textContent, 'enabled · applied');
assert.equal(el('s-recipe-unified').textContent, 'on');
assert.equal(el('s-recipe-dynamic').textContent, 'on');
assert.equal(el('s-recipe-mtp').textContent, 'off');
assert.equal(el('s-variant').textContent, 'q4native');
assert.equal(el('s-family').textContent, 'q4native-resident-262k');
assert.equal(el('s-profile').textContent, 'q4native-262k-c4');
assert.equal(el('s-r-modes').textContent, 'auto → stable');
assert.match(el('s-geom').textContent, /C=4.*ctx=262144.*chunk=4096/);
assert.equal(el('s-autosafe').textContent, '降级 · near · heavy · free 22165.0 MiB');
assert.equal(el('s-recipe-loop').textContent, 'off / off');
assert.equal(el('s-restart').textContent, 'NINFER_PREFILL_KEEP_TAIL_CAPTURE');
assert.match(el('s-r-live').textContent, /quantum=8.*turns=3.*mixed-batch.*freeze=4 \(armed\)/);
assert.match(el('s-hs-phase').textContent, /profiled/);
assert.match(el('s-hs-policy').textContent, /policy=dynamic.*adaptive=on.*fallback=off/);
assert.equal(el('s-hs-key').textContent, 'q4native / 4k / rk4v4 / auto');
assert.equal(el('s-hs-cov').textContent, 'cov 90.6% · base 80.0% · conf 93.0%');
assert.equal(el('s-hs-low').textContent, '1');
assert.equal(el('s-hs-gen').textContent, 'gen 2 · switches 1 · route_samples 1600');
assert.equal(el('s-hs-last').textContent, '1234 ms');
assert.equal(el('s-hs-profile').textContent, '(dynamic / none)');
assert.match(el('s-hs-reason').textContent, /q4native\/4k\/rk4v4\/auto\/dynamic/);
assert.equal(el('s-hs-pending').textContent, 'off · —');
assert.equal(el('s-hs-applied').textContent, 'idle');
assert.equal(el('s-hs-lock').textContent, 'unlocked');
assert.equal(el('s-hs-profiles-count').textContent, '2');
assert.match(el('hsProfileSelect').innerHTML, /profiles\/expert-profile-4k-rk4v4\.bin/);
assert.equal(el('hsProfileSelect').disabled, false);
assert.ok(hsButtons.every(b => b.disabled === false));

// Unified recipe default gate (NINFER_CONTROLLER_RECIPE unset): q4native enables unified;
// auto-safe has no downgrade yet (full tier) and dynamic can be turned off by a fixed profile.
globalThis.ENGINE.recipe = { ...state.recipe, gate: 'default', default_enabled: true,
  unified: true, auto_safe: false, auto_safe_tier: 'full', auto_safe_heavy: true,
  auto_safe_free_mib: 24500.0, dynamic: false };
renderControlState();
assert.equal(el('s-recipe-gate').textContent, 'gate=default · default_enabled');
assert.equal(el('s-recipe-state').textContent, 'enabled · applied');
assert.equal(el('s-recipe-unified').textContent, 'on');
assert.equal(el('s-recipe-dynamic').textContent, 'off');
assert.equal(el('s-recipe-mtp').textContent, 'off');
assert.equal(el('s-autosafe').textContent, '未降级 · full · heavy · free 24500.0 MiB');
// Gate=default on a non-q4native scene stays on the old defaults (recipe not enabled).
globalThis.ENGINE.recipe = { ...state.recipe, gate: 'default', default_enabled: true,
  enabled: false, applied: false, unified: false };
renderControlState();
assert.equal(el('s-recipe-gate').textContent, 'gate=default · default_enabled');
assert.equal(el('s-recipe-state').textContent, 'disabled（gate=default）');
assert.equal(el('s-recipe-unified').textContent, 'off');
assert.equal(el('s-autosafe').textContent, '—');
globalThis.ENGINE.recipe = state.recipe;
renderControlState();

// Strata R1/R2 hot-set policy + prefill host staging (recipe.hot_set.strata / .staging).
// The engine reports these as optional sub-objects: a complete sample renders compactly,
// and an engine that does not report them yet renders "—" everywhere without throwing.
const strataSample = {
  enabled: true, mode: 'round-boundary', reason: 'round boundary hot swap',
  config: { admit_margin: 1.25, min_heat: 2.0, cooldown_rounds: 2, swap_budget: 192,
            decay: 0.5, prompt_weight: 0.5, prompt_max_add: 6.0 },
  round: 5, heat_cells: 12, heat_total: 34.5,
  candidates: 30, victims: 12, swaps_total: 8, swaps_last: 2, swap_budget_last: 64,
  deferred: 3, cooldown_protected: 4, saturated: true,
  state_lanes: 7, running_peak: 1, lanes_source: 'state-image',
  prompt_warm: { enabled: false, samples: 7, layers: 32, applied: 0 },
  prefetch: { region_slots_per_bank: 8, lanes: 7, routes: 120, hits: 96, hit_rate: 0.8,
              plan_armed: true, plan_cutoff_layers: 2, plan_delta_per_layer: 11,
              plan_slots_per_bank: 8, plan_lanes: 7, plan_reason: 'cost model',
              decision: 'auto-off', reason: 'profile cold share 0.0013 below auto threshold 0.0500',
              source: 'off', source_decision: 'auto-off', source_reason: 'no prediction region carved' },
  ring: { pred_ring_armed: true, ring_slots: 64, depth: 4,
          pred_ring_decision: 'auto-off', pred_ring_reason: 'no prediction region/source selected',
          expert_ring_decision: 'auto-off', expert_ring_reason: 'known short-prompt defect',
          device_admit_ring_decision: 'auto-off', device_admit_ring_reason: 'experimental',
          ring2_decision: 'auto-off', ring2_reason: 'experimental' },
  upload: { pool_mib: 512.5, uploads: 12, fill_ahead_outstanding: 2, async_upload: true },
  fallback: true, fallback_reason: 'heat below min_heat',
  last_action: 'swap', last_action_ms: 123, last_round_ms: 4.25,
};
const stagingSample = {
  env: 'auto', enabled: true, status: 'active', reason: 'auto staged first prefill chunk',
  arena_bytes: 268435456, arena_mib: 256.0, peak_arena_mib: 300.5,
  staged_bytes_total: 13107200, staged_experts_total: 160, layers: 4, copies: 8,
  refused: 2, budget_denied: 1, last_bytes: 1572864, last_experts: 16,
};
state.recipe.hot_set.strata = strataSample;
state.recipe.hot_set.staging = stagingSample;
await refreshLoopState();
assert.equal(el('s-strata-mode').textContent,
  'mode=round-boundary · enabled=on · reason=round boundary hot swap');
assert.equal(el('s-strata-config').textContent,
  'admit_margin=1.25 · min_heat=2 · cooldown_rounds=2 · swap_budget=192 · decay=0.5 · prompt_weight=0.5 · prompt_max_add=6');
assert.equal(el('s-strata-heat').textContent, 'heat_cells=12 · heat_total=34.5');
assert.equal(el('s-strata-round').textContent, 'round=5');
assert.equal(el('s-strata-candidates').textContent, 'candidates=30 · victims=12');
assert.equal(el('s-strata-swaps').textContent, 'total=8 · last=2 · budget_last=64 · deferred=3');
assert.equal(el('s-strata-budget').textContent,
  'swap_budget=192 · budget_last=64 · saturated=on · lanes=7(state-image)');
assert.equal(el('s-strata-cooldown').textContent, 'cooldown_protected=4');
assert.equal(el('s-strata-prompt').textContent,
  'enabled=off（默认关） · samples=7 · layers=32 · applied=0');
assert.equal(el('s-strata-prefetch').textContent,
  'region_slots=8 · lanes=7 · plan=armed(cutoff=2,delta=11,slots=8,lanes=7) · routes=120 · hits=96 · hit_rate=80.0%');
assert.equal(el('s-strata-ring').textContent,
  'pred_ring_armed=on · ring_slots=64 · depth=4');
assert.equal(el('s-strata-prediction').textContent,
  'prefetch=auto-off (profile cold share 0.0013 below auto threshold 0.0500) · source=off · pred_ring=auto-off · expert_ring=auto-off · ring2=auto-off');
assert.equal(el('s-strata-upload').textContent,
  'pool=512.5 MiB · uploads=12 · fill_ahead=2 · async=on');
assert.equal(el('s-strata-last').textContent,
  'last_action=swap · last_action_ms=123 · last_round_ms=4.25');
assert.equal(el('s-strata-fallback').textContent, 'fallback=on · reason=heat below min_heat');
assert.equal(el('s-staging-env').textContent, 'env=auto · enabled=on');
assert.equal(el('s-staging-status').textContent, 'status=active');
assert.equal(el('s-staging-arena').textContent, 'arena=256.0 MiB · peak=300.5 MiB');
assert.equal(el('s-staging-copies').textContent,
  'staged=12.5 MiB · experts=160 · layers=4 · copies=8 · last=1.5 MiB / 16 experts');
assert.equal(el('s-staging-budget').textContent, 'refused=2 · budget_denied=1');
assert.equal(el('s-staging-reason').textContent, 'reason=auto staged first prefill chunk');
// Existing hot-set fields stay untouched by the new sub-objects.
assert.match(el('s-hs-policy').textContent, /policy=dynamic.*adaptive=on.*fallback=off/);
// Chinese-first summary derived from the same engine fields (no local estimation).
assert.equal(el('h-kpi-state-tag').textContent, '热集运行中');
assert.equal(el('h-kpi-phase').textContent, '已画像');
assert.equal(el('h-kpi-seed').textContent, '自适应热集');
assert.equal(el('h-kpi-coverage').textContent, '90.6%');
assert.equal(el('h-kpi-coverage-sub').textContent, '基线 80.0% · 置信度 93.0% · 路由采样 1,600');
assert.equal(el('h-kpi-swaps').textContent, '2 / 64');
assert.equal(el('h-kpi-swaps-sub').textContent, '累计 8 · 延期 3 · 保护 4');
assert.equal(el('h-kpi-lanes').textContent, '7');
assert.equal(el('h-kpi-lanes-sub').textContent, '来源 动态 State 席位 · 运行峰值 1');
assert.equal(el('h-kpi-round').textContent, '第 5 轮');
assert.equal(el('h-kpi-round-sub').textContent, '候选 30 · 淘汰 12');
assert.equal(el('h-kpi-last').textContent, '已换座 · 耗时 4.25 ms');
assert.match(el('h-kpi-stamp').textContent, /^热集数据 .+ · 实时$/);
assert.equal(el('h-kpi-gate').textContent,
  '当前有 2 个请求进行中（路由采样 1,600）；热集轮次只在空闲边界推进，数值暂时不变属正常。');
assert.equal(el('h-dec-prefetch').textContent, '自动关闭');
assert.equal(el('h-dec-prefetch-detail').textContent,
  '区域 8 槽/bank · 7 通道 · 计划已投入（截止 2 层 / 增量 11） · 命中 96 / 120（80.00%）');
assert.equal(el('h-dec-prefetch-reason').textContent, '画像冷份额 0.13%，低于自动阈值 5%');
assert.equal(el('h-dec-source').textContent, '关闭');
assert.equal(el('h-dec-source-detail').textContent, '未选择预测源');
assert.equal(el('h-dec-source-reason').textContent, '未划分预取区域');
assert.equal(el('h-dec-predring').textContent, '已启用');
assert.equal(el('h-dec-predring-reason').textContent, '未选择预取区域或预测源');
assert.equal(el('h-dec-expertring').textContent, '自动关闭');
assert.equal(el('h-dec-otherrings').textContent, '自动关闭');
assert.match(el('h-staging-status').innerHTML, /启用中/);
assert.match(el('h-staging-status').innerHTML, /256\.0 MiB/);
assert.equal(el('h-staging-detail').textContent, '预算 — · 显存保留 —');
assert.equal(el('h-staging-usage').textContent, '已暂存 12.5 MiB · 拒绝 2 / 超预算 1');

// prompt_warm.enabled=true is shown as on; all counters still come from the engine.
globalThis.ENGINE.recipe = { ...state.recipe, hot_set: { ...state.recipe.hot_set,
  strata: { ...strataSample, prompt_warm: { enabled: true, samples: 7, layers: 32, applied: 5 } } } };
renderControlState();
assert.equal(el('s-strata-prompt').textContent, 'enabled=on · samples=7 · layers=32 · applied=5');
// Engine sentinel -1 means "no hit sample yet"; it must never render as -100.0%.
globalThis.ENGINE.recipe = { ...state.recipe, hot_set: { ...state.recipe.hot_set,
  strata: { ...strataSample, prefetch: { ...strataSample.prefetch, hit_rate: -1 } } } };
renderControlState();
assert.match(el('s-strata-prefetch').textContent, /hit_rate=—/);
assert.doesNotMatch(el('s-strata-prefetch').textContent, /-100\.0%/);
assert.match(el('h-dec-prefetch-detail').textContent, /暂无样本/);
// Dynamic prefetch region: the controller's runtime enable/disable reasons must render in Chinese.
globalThis.ENGINE.recipe = { ...state.recipe, hot_set: { ...state.recipe.hot_set,
  strata: { ...strataSample, prefetch: { ...strataSample.prefetch,
    decision: 'auto-on', region_slots_per_bank: 6, lanes: 1, plan_armed: true,
    plan_cutoff_layers: 2, plan_slots_per_bank: 6, plan_lanes: 1, plan_reason: 'cost model',
    reason: 'dynamic hot-set cold share 0.368136 >= auto threshold 0.05; region resized 0 -> 6 slot(s)/bank from measured seat coverage',
    source: 'prev', source_decision: 'auto-on',
    source_reason: 'controller selected previous-step host history (dynamic prefetch region)' } } } };
renderControlState();
assert.equal(el('h-dec-prefetch-reason').textContent,
  '动态热集冷份额 36.8% ≥ 自动阈值 5%；按实测座位覆盖将区域 0 → 6 槽/bank');
assert.equal(el('h-dec-source-reason').textContent, '控制器按动态冷份额选择上一步主机路由历史');
globalThis.ENGINE.recipe = { ...state.recipe, hot_set: { ...state.recipe.hot_set,
  strata: { ...strataSample, prefetch: { ...strataSample.prefetch,
    decision: 'auto-off', region_slots_per_bank: 0,
    reason: 'region released to 0 slot(s)/bank at idle boundary: measured prefetch hit rate below 0.5% over >=4096 routes',
    source: 'off', source_decision: 'auto-off', source_reason: 'no prediction region carved' } } } };
renderControlState();
assert.equal(el('h-dec-prefetch-reason').textContent,
  '≥4096 路由样本实测命中率低于 0.5%，释放区域到 0 槽/bank');
// P0 (2026-12-28): automatic trials are off by default; explicit opt-in stays available.
globalThis.ENGINE.recipe = { ...state.recipe, hot_set: { ...state.recipe.hot_set,
  strata: { ...strataSample, prefetch: { ...strataSample.prefetch,
    decision: 'auto-off', region_slots_per_bank: 0,
    reason: 'automatic prefetch trials disabled after P0 soak (0.70% hit, negative net benefit); set NINFER_PREFETCH_SLOTS=N or NINFER_PREFETCH_DYNAMIC=1 to opt in',
    source: 'off', source_decision: 'auto-off', source_reason: 'no prediction region carved' } } } };
renderControlState();
assert.equal(el('h-dec-prefetch-reason').textContent,
  '自动预取试探已在 P0 标定后关闭（实测命中率 0.70%、净收益为负）；显式设置 NINFER_PREFETCH_SLOTS 或 NINFER_PREFETCH_DYNAMIC=1 可启用');
globalThis.ENGINE.recipe = { ...state.recipe, hot_set: { ...state.recipe.hot_set,
  strata: { ...strataSample, prefetch: { ...strataSample.prefetch,
    decision: 'auto-off', region_slots_per_bank: 0,
    reason: 'region released to 0 slot(s)/bank at idle boundary: rate-sized to 0 slots: measured hit rate 0.7029% below cost-model floor',
    source: 'off', source_decision: 'auto-off', source_reason: 'no prediction region carved' } } } };
renderControlState();
assert.equal(el('h-dec-prefetch-reason').textContent,
  '按实测命中率折算槽位为 0（低于代价模型下限），释放区域到 0 槽/bank 并回退 8 个空闲轮次');

// Missing strata/staging (old engine or gate off): no exception, every new row reads "—".
delete state.recipe.hot_set.strata;
delete state.recipe.hot_set.staging;
await refreshLoopState();
for (const id of [...STRATA_IDS, ...STAGING_IDS])
  assert.equal(el(id).textContent, '—', `missing strata/staging fallback ${id}`);
assert.equal(el('h-kpi-state-tag').textContent, '热集未上报');
assert.equal(el('h-kpi-phase').textContent, '已画像', 'phase comes from hot_set state machine even when strata is absent');
assert.equal(el('h-dec-prefetch').textContent, '未上报');
assert.equal(el('h-staging-status').textContent, '未上报');

// Present but partial objects: missing fields read "—", prompt_warm defaults to off,
// "unreported" is labelled, and arena MiB can come from engine-reported byte counters.
globalThis.ENGINE.recipe = { ...state.recipe, hot_set: { ...state.recipe.hot_set,
  strata: { mode: 'unreported' }, staging: { arena_bytes: 268435456, peak_arena_bytes: 314572800 } } };
renderControlState();
assert.equal(el('s-strata-mode').textContent, 'mode=unreported（未上报） · enabled=— · reason=—');
assert.equal(el('s-strata-config').textContent,
  'admit_margin=— · min_heat=— · cooldown_rounds=— · swap_budget=— · decay=— · prompt_weight=— · prompt_max_add=—');
assert.equal(el('s-strata-heat').textContent, 'heat_cells=— · heat_total=—');
assert.equal(el('s-strata-round').textContent, 'round=—');
assert.equal(el('s-strata-prompt').textContent,
  'enabled=off（默认关） · samples=— · layers=— · applied=—');
assert.equal(el('s-strata-prefetch').textContent,
  'region_slots=— · routes=— · hits=— · hit_rate=—');
assert.equal(el('s-strata-ring').textContent, 'pred_ring_armed=— · ring_slots=— · depth=—');
assert.equal(el('s-strata-prediction').textContent,
  'prefetch=— (—) · source=— · pred_ring=— · expert_ring=— · ring2=—');
assert.equal(el('s-strata-upload').textContent, 'pool=— · uploads=— · fill_ahead=— · async=—');
assert.equal(el('s-strata-last').textContent,
  'last_action=— · last_action_ms=— · last_round_ms=—');
assert.equal(el('s-strata-fallback').textContent, 'fallback=— · reason=—');
assert.equal(el('s-staging-env').textContent, 'env=— · enabled=—');
assert.equal(el('s-staging-status').textContent, 'status=—');
assert.equal(el('s-staging-arena').textContent, 'arena=256.0 MiB · peak=300.0 MiB');
assert.equal(el('s-staging-copies').textContent,
  'staged=— · experts=— · layers=— · copies=— · last=—');
assert.equal(el('s-staging-budget').textContent, 'refused=— · budget_denied=—');
assert.equal(el('s-staging-reason').textContent, 'reason=—');
globalThis.ENGINE.recipe = state.recipe;
renderControlState();
for (const id of [...STRATA_IDS, ...STAGING_IDS])
  assert.equal(el(id).textContent, '—', `restored missing fallback ${id}`);

// Task-62 rate basis text: band uses decode/prefill keys (not decode_tps) and labels 5 s/15 s/cumulative.
globalThis.ENGINE.rate = {
  basis: 'service_interval_wall', idle_included: true, decode_tps: 111.234, prefill_tps: 819.2,
  window_seconds: 5, band: { decode: [90.0, 150.0], prefill: [800.0, 900.0] },
  rolling_15s: { decode_tps: 120.001, prefill_tps: 900.0, window_seconds: 15 },
  rolling_30s: { decode_tps: 130.5, prefill_tps: 1000.0, window_seconds: 30 },
  cumulative: { decode_tps: 100.0, prefill_tps: 700.0, window_seconds: 180 },
};
assert.equal(rateBasisText('decode', 1),
  '15 s wall 120.0 · 5 s wall avg incl. idle 111.2 · 5 s band 1s min–max 90.0–150.0 · 累计均值 100.0 tok/s（3.0 min wall）');
assert.equal(rateBasisText('prefill', 0),
  '15 s wall 900 · 5 s wall avg incl. idle 819 · 5 s band 1s min–max 800–900 · 累计均值 700 tok/s（3.0 min wall）');
// The visible decode/prefill card sub-line is compact; the full basis remains available via
// rateBasisText (element title) and the chart note.
assert.equal(rateCompactText('decode', 1), '15s 120.0 · 5s 111.2 · 累计 100.0 tok/s（3.0 min）');
assert.equal(rateCompactText('prefill', 0), '15s 900 · 5s 819 · 累计 700 tok/s（3.0 min）');
assert.equal(rateCompactText('decode', 1, {unit:false, span:false}), '15s 120.0 · 5s 111.2 · 累计 100.0');
assert.equal(rateCompactText('decode', 1, {en:true}), '15s 120.0 · 5s 111.2 · cum 100.0 tok/s (3.0 min)');
assert.equal(rateCompactText('prefill', 0, {en:true}), '15s 900 · 5s 819 · cum 700 tok/s (3.0 min)');
assert.ok(rateCompactText('decode', 1).length * 2 < rateBasisText('decode', 1).length, 'visible sub-line is much shorter');
assert.match(html, /\$\('f-dec-sub'\)\.textContent = rateCompactText\('decode', 1, \{unit:false, span:false\}\)/);
assert.match(html, /\$\('f-pre-sub'\)\.textContent = rateCompactText\('prefill', 0, \{unit:false, span:false\}\)/);
assert.match(html, /\$\('i-dec-sub'\)\.textContent = rateCompactText\('decode', 1, \{en:true\}\)/);
assert.match(html, /\$\('i-pre-sub'\)\.textContent = rateCompactText\('prefill', 0, \{en:true\}\)/);
assert.equal(lastCompletedText([]), '最近完成请求：—（尚无 request_completed 事件）');
const lm = lastCompletedText([
  { kind: 'first_token', request_id: 7, timestamp_unix_ms: 100, details: { ttft_seconds: 2.1 } },
  { kind: 'request_completed', request_id: 7, timestamp_unix_ms: 101,
    details: { prompt_tokens: 100, completion_tokens: 24, prefill_seconds: 2.0, decode_seconds: 0.5,
               ttft_seconds: 2.1, total_seconds: 2.6, computed_prefill_tokens: 1024 } },
]);
assert.equal(lm, '最近完成 #7 · 预填充活跃 512 tok/s · 生成活跃 46.0 tok/s · 输入 100 → 输出 24 个 · 首字延迟 2.10 s · 总耗时 2.60 s');

// sample(): main decode/prefill series use 30 s rolling (15 s then 5 s fallback); 5 s series
// remain available for the chart toggle with their 1 s band.
const s0 = html.indexOf('function sample('), s1 = html.indexOf('function demoSample(', s0);
assert.ok(s0 > 0 && s1 > s0);
const makeSample = new Function('ENGINE', 'METRICS', 'triple', 'engineLive',
  html.slice(s0, s1) + '; return sample;');
const MT = Object.fromEntries(['decode','prefill','decode5','prefill5','ttft','upload','cover','prefetch','publish','spill','capt','miss'].map(k => [k, {}]));
const tr = (v, band) => (v == null || !isFinite(v)) ? [null, null, null]
  : [v, (band && band[0] != null) ? band[0] : v, (band && band[1] != null) ? band[1] : v];
const sampleFn = makeSample({ rate: globalThis.ENGINE.rate, recentTtft: [] }, MT, tr, () => true);
const sv = sampleFn({ live: true });
assert.equal(sv.decode[0], 130.5);
assert.equal(sv.prefill[0], 1000);
assert.equal(sv.decode5[0], 111.234);
assert.deepEqual(sv.decode5.slice(1), [90, 150]);
assert.equal(el('s-loop-active').textContent, 'mode=auto · active_passes=2 · bypass=off');
assert.equal(el('s-loop-cap').textContent, 'max=3 · passes=2 · default=2');
assert.equal(el('s-loop-avail').textContent, '[2, 3]');
assert.equal(el('s-wddm').textContent, 'enabled=on · active=on');
assert.equal(el('s-wddm-free').textContent, '645.5 MiB');
assert.equal(el('s-wddm-shrink').textContent, '2');
assert.equal(el('s-ctl-modes').textContent, 'requested=auto → effective=stable');
assert.match(el('s-ctl-detail').textContent, /seq=3 · live=on · mode_live=on · applied/);
assert.match(el('s-env-sum').textContent, /startup_env_defaults · 2 项/);
assert.equal(el('s-startup-env').textContent, 'NINFER_QSA_STREAM_SLOTS=49152\nNINFER_TIER_PLE=1');
assert.match(el('s-driven').textContent, /控制面/);

// Phase values used by the state machine are labelled, not shown raw/blank.
for (const [phase, re] of [['bootstrap', /bootstrap/], ['learning', /learning/],
  ['profiled', /profiled/], ['fallback_dynamic', /fallback_dynamic/], ['fixed', /fixed/],
  ['off', /off/]]) assert.match(hotSetPhaseText(phase), re);
assert.equal(controlPct(null), '—');
assert.equal(controlPct(0.91234), '91.2%');

// Recipe gate disabled: do not claim the profile/hot-set state is applied.
globalThis.ENGINE.recipe = { gate: 'off', default_enabled: false, enabled: false, unified: false,
  hot_set: { ...state.recipe.hot_set, phase: 'bootstrap',
  policy: 'dynamic', adaptive: true, profile: '' } };
globalThis.ENGINE.loop = null;
globalThis.ENGINE.info.loop = null;
renderControlState();
assert.match(el('s-recipe-state').textContent, /disabled/);
assert.equal(el('s-recipe-gate').textContent, 'gate=off');
assert.equal(el('s-recipe-state').textContent, 'disabled（gate=off）');
assert.equal(el('s-recipe-unified').textContent, 'off');
assert.equal(el('s-recipe-dynamic').textContent, 'on');
assert.equal(el('s-recipe-mtp').textContent, '—');
assert.equal(el('s-autosafe').textContent, '—');
assert.equal(el('s-loop-active').textContent, '未加载');
assert.equal(el('s-profile').textContent, '—');
assert.equal(el('s-strata-mode').textContent, '—');
assert.equal(el('s-staging-status').textContent, '—');

// Failure path: preserve a readable error instead of stale values pretending to be live.
globalThis.fetch = async () => ({ ok: false, status: 503, json: async () => ({}) });
await refreshLoopState();
assert.match(globalThis.ENGINE.controlStateError, /HTTP 503/);
assert.match(el('s-driven').textContent, /控制面不可用：HTTP 503/);

// Runtime hot-set write: POST /api/control/hot_set, adopt response, show queued/pending.
const rtState = JSON.parse(JSON.stringify(state));
globalThis.ENGINE.recipe = rtState.recipe;
let lastHotPost = null;
globalThis.fetch = async (url, opts = {}) => {
  if (url === '/api/control/hot_set') {
    lastHotPost = JSON.parse(opts.body);
    rtState.recipe.hot_set = Object.assign({}, rtState.recipe.hot_set, {
      pending: true, pending_action: 'policy:off',
    });
    return { ok: true, status: 202, json: async () => ({ ok: true, queued: true, applied: false,
      detail: 'queued; applied at next idle boundary', hot_set: rtState.recipe.hot_set }) };
  }
  if (url === '/api/control/state') return { ok: true, status: 200, json: async () => rtState };
  throw new Error('unexpected fetch ' + url);
};
await renderControlState();
const r1 = await postHotSet({ policy: 'off' });
assert.deepEqual(lastHotPost, { policy: 'off' });
assert.equal(r1.queued, true);
assert.match(el('hsResult').textContent, /queued/);
assert.match(el('s-hs-pending').textContent, /on · policy:off/);

// Profile select posts the discovered profile name; clearing sends "".
el('hsProfileSelect').value = 'profiles/expert-profile-262k-rk4v4.bin';
await applyHotSetProfile();
assert.deepEqual(lastHotPost, { profile: 'profiles/expert-profile-262k-rk4v4.bin' });
await postHotSet({ profile: '' });
assert.deepEqual(lastHotPost, { profile: '' });

// env_locked: controls disabled, a 409 is surfaced as an error (not success).
rtState.recipe.hot_set = Object.assign({}, rtState.recipe.hot_set, {
  env_locked: true, env_lock_reason: 'NINFER_EXPERT_PROFILE=...' });
globalThis.fetch = async (url, opts = {}) => {
  if (url === '/api/control/hot_set') return { ok: false, status: 409,
    json: async () => ({ ok: false, error: 'hot-set is locked by startup environment', detail: 'explicit profile env' }) };
  if (url === '/api/control/state') return { ok: true, status: 200, json: async () => rtState };
  throw new Error('unexpected fetch ' + url);
};
await refreshLoopState();
assert.equal(el('hsProfileSelect').disabled, true);
assert.ok(hsButtons.every(b => b.disabled === true));
assert.match(el('s-hs-lock').textContent, /locked · NINFER_EXPERT_PROFILE/);
const r2 = await postHotSet({ adaptive: false });
assert.equal(r2, null);
assert.match(el('hsResult').textContent, /Hot-set 控制被拒绝/);

// CUDA Graph value comes from /monitor/info.configuration, never hard-coded by the page.
globalThis.ENGINE.info = { configuration: { 'engine.cuda_graph': false } };
assert.equal(engineCudaGraphFromInfo(), false);
globalThis.ENGINE.info = { configuration: { 'engine.cuda_graph': true } };
assert.equal(engineCudaGraphFromInfo(), true);
globalThis.ENGINE.info = { configuration: {} };
assert.equal(engineCudaGraphFromInfo(), null);

// engine.cuda_graph is only the whole-step/target graph. The display must not read a bare "off"
// as "no CUDA graph anywhere": DFlash2 has a default-on pack-block draft graph, MTP's spec graph
// is experimental. Drive all three cases through the pure helper.
globalThis.ENGINE.info = { configuration: { 'engine.cuda_graph': false, 'speculative.backend': 'dflash2' } };
assert.equal(engineSpecBackendFromInfo(), 'dflash2');
let graphDisplay = engineGraphDisplayFromInfo();
assert.equal(graphDisplay.state, '关（仅整步 eager）· DFlash2 pack 图默认开');
assert.match(graphDisplay.detail, /engine\.cuda_graph=off/);
assert.match(graphDisplay.detail, /DFlash2 pack-block 草稿图默认开/);
assert.match(graphDisplay.detail, /NINFER_DFLASH2_PACK_GRAPH=1/);
assert.match(graphDisplay.detail, /仅调试关闭/);

globalThis.ENGINE.info = { configuration: { 'engine.cuda_graph': false, 'speculative.backend': 'mtp' } };
graphDisplay = engineGraphDisplayFromInfo();
assert.equal(graphDisplay.state, '关（整步 eager · MTP spec 图实验性）');
assert.match(graphDisplay.detail, /engine\.cuda_graph=off/);
assert.match(graphDisplay.detail, /MTP target\/spec graph eager/);
assert.match(graphDisplay.detail, /NINFER_SPEC_GRAPH=1/);
assert.match(graphDisplay.detail, /实验性/);

globalThis.ENGINE.info = { configuration: { 'engine.cuda_graph': true, 'speculative.backend': 'mtp' } };
graphDisplay = engineGraphDisplayFromInfo();
assert.match(graphDisplay.state, /MTP spec 图实验性/);
assert.match(graphDisplay.detail, /engine\.cuda_graph=on/);
assert.match(graphDisplay.detail, /实验性开启/);

globalThis.ENGINE.info = { configuration: { 'engine.cuda_graph': false, 'speculative.backend': 'none' } };
graphDisplay = engineGraphDisplayFromInfo();
assert.equal(graphDisplay.state, '关（engine.cuda_graph）');
assert.match(graphDisplay.detail, /backend=none/);

globalThis.ENGINE.info = { configuration: { 'engine.cuda_graph': false } };
graphDisplay = engineGraphDisplayFromInfo();
assert.equal(graphDisplay.state, '关（engine.cuda_graph）');
assert.equal(graphDisplay.detail, 'engine.cuda_graph=off');

// The live renderer must use the explanatory display for both graph cells, not the bare boolean.
assert.match(html, /engineGraphDisplayFromInfo\(\)/);
assert.match(html, /\$\('p-graph'\)\.textContent = graphDisplay\.state/);
assert.match(html, /\$\('d-graph'\)\.textContent = graphDisplay\.detail/);

// Startup env form: a pre-unified localStorage object with lUseTuned=true must be migrated to
// legacy-off (never auto-inject NINFER_CONSOLE_TUNED); the three-state gate defaults to auto
// (env unset), and the legacy checkbox forces NINFER_CONSOLE_TUNED=1 + NINFER_CONTROLLER_RECIPE=0.
const formStart = html.indexOf('const FORM_KEY =');
const formEnd = html.indexOf('const LOPTS = [', formStart);
assert.ok(formStart > 0 && formEnd > formStart, 'startup env form block must exist');
const formBlock = html.slice(formStart, formEnd);
let formStored = new Map();
const formStorage = {
  getItem: k => formStored.has(k) ? formStored.get(k) : null,
  setItem: (k, v) => formStored.set(k, String(v)),
};
let formEls = new Map();
const formEl = id => {
  let e = formEls.get(id);
  if (!e) { e = { id, value: '', checked: false }; formEls.set(id, e); }
  return e;
};
const form = new Function('L', 'localStorage',
  formBlock + '; return { collectConsoleEnv, saveHotSetForm, restoreHotSetForm, syncLegacyRecipe, HS_KEYS };'
)(formEl, formStorage);
assert.ok(form.HS_KEYS.some(([id, key]) => id === 'lRecipeGate' && key === 'NINFER_CONTROLLER_RECIPE'));
assert.ok(!form.HS_KEYS.some(([id]) => id === 'lUseTuned'), 'legacy preset is not a normal env select');
formEl('lRecipeGate').value = '';
formStorage.setItem('ninfer.hotset.launch', JSON.stringify({
  lUseTuned: true, lRecipeGate: '1', lHsAdaptive: '1', lWddm: '0',
}));
form.restoreHotSetForm();
assert.equal(formEl('lUseTuned').checked, false, 'old lUseTuned=true must not re-enable legacy');
assert.equal(formEl('lRecipeGate').value, '', 'pre-unified saved gate must fall back to auto');
assert.equal(formEl('lHsAdaptive').value, '1');
assert.equal(formEl('lWddm').value, '0');
let envFromForm = form.collectConsoleEnv();
assert.equal(envFromForm.NINFER_CONSOLE_TUNED, undefined);
assert.equal(envFromForm.NINFER_CONTROLLER_RECIPE, undefined, 'auto gate must not send the env');
assert.equal(envFromForm.NINFER_EXPERT_PROFILE_ADAPTIVE, '1');
const migrated = JSON.parse(formStorage.getItem('ninfer.hotset.launch'));
assert.equal(migrated.schema, 2);
assert.equal(migrated.lUseTuned, false);
assert.equal(migrated.lRecipeGate, '');
// Auto = env unset; explicit 0/1 are pass-through options.
formEl('lRecipeGate').value = '0';
assert.equal(form.collectConsoleEnv().NINFER_CONTROLLER_RECIPE, '0');
formEl('lRecipeGate').value = '1';
envFromForm = form.collectConsoleEnv();
assert.equal(envFromForm.NINFER_CONTROLLER_RECIPE, '1');
assert.equal(envFromForm.NINFER_CONSOLE_TUNED, undefined);
// Manual legacy rollback: the checkbox forces recipe=0 even when the select says 1.
formEl('lUseTuned').checked = true;
envFromForm = form.collectConsoleEnv();
assert.equal(envFromForm.NINFER_CONSOLE_TUNED, '1');
assert.equal(envFromForm.NINFER_CONTROLLER_RECIPE, '0');
form.syncLegacyRecipe();
assert.equal(formEl('lRecipeGate').value, '0');
formEl('lUseTuned').checked = false;
form.syncLegacyRecipe();
assert.equal(formEl('lRecipeGate').value, '', 'unchecking legacy returns to auto/default');
// Saving the new schema keeps an explicit modern gate choice, while the legacy flag is still
// persisted only after an intentional manual tick (never from old storage).
formEl('lRecipeGate').value = '1';
form.saveHotSetForm();
const savedModern = JSON.parse(formStorage.getItem('ninfer.hotset.launch'));
assert.equal(savedModern.schema, 2);
assert.equal(savedModern.lUseTuned, false);
assert.equal(savedModern.lRecipeGate, '1');

// Dynamic resource / concurrency-slot panel: exact /control/state.runtime schema, with safe
// fallback when the runtime object is absent (old engine) or partially populated.
const rtStart = html.indexOf('function runtimeHasData(');
const rtEnd = html.indexOf('function renderInstanceLive(', rtStart);
assert.ok(rtStart > 0 && rtEnd > rtStart, 'runtime panel render block must exist');
const runtimeBlock = html.slice(rtStart, rtEnd);
const rtEls = new Map();
const rtEl = id => {
  let e = rtEls.get(id);
  if (!e) { e = { id, textContent: '', style: {}, innerHTML: '' }; rtEls.set(id, e); }
  return e;
};
const rtFmtInt = v => (v == null || !isFinite(v)) ? '—' : Math.round(v).toLocaleString('en-US');
const rtControlBool = v => v ? 'on' : 'off';
const rtEngine = { controlStateAt: Date.now() };
const rtPanel = new Function('$', 'fmtInt', 'controlBool', 'ENGINE',
  runtimeBlock + '; return { renderRuntimePanel, runtimeWddmView, runtimeQsaText };'
)(rtEl, rtFmtInt, rtControlBool, rtEngine);
const runtimeSample = {
  configured_concurrency: 4, running_requests: 2, prefilling_requests: 1,
  decode_ready_requests: 1, waiting_requests: 3, available_concurrency_slots: 2,
  state_image_active_base_slots: 3, state_image_max_base_slots: 4,
  expert_pool_mib: 14000.0, qsa_stream_enabled: true, qsa_stream_slots: 49152,
  qsa_stream_window_blocks: 32, free_mib: 1234.5, wddm_active: true,
};
rtPanel.renderRuntimePanel(runtimeSample);
assert.match(rtEl('i-rt-stamp').textContent, /^runtime · /);
assert.equal(rtEl('i-rt-state-active').textContent, '3');
assert.equal(rtEl('i-rt-state-max').textContent, '4');
assert.equal(rtEl('i-rt-ec').textContent, '14,000 MiB');
assert.equal(rtEl('i-rt-qsa').textContent, '已启用 · 49,152 / 32');
assert.equal(rtEl('i-rt-wddm').textContent, '显存压力');
assert.equal(rtEl('i-rt-free').textContent, '1,234.5 MiB');
assert.equal(rtEl('i-kpi-running').textContent, '2 / 4');
assert.equal(rtEl('i-kpi-running-sub').textContent, 'avail 2 · waiting 3 · prefill 1 · decode 1');
// qsa_stream_enabled=false still shows the raw zero counters with an off marker; free_mib=-1
// is treated as "no sample" rather than negative MiB.
rtPanel.renderRuntimePanel({ ...runtimeSample, qsa_stream_enabled: false, qsa_stream_slots: 0,
  qsa_stream_window_blocks: 0, free_mib: -1, wddm_active: false });
assert.equal(rtEl('i-rt-qsa').textContent, '未启用 · 0 / 0');
assert.equal(rtEl('i-rt-wddm').textContent, '正常');
assert.equal(rtEl('i-rt-free').textContent, '—');
// Missing runtime (old engine / failed state fetch) is a safe, complete fallback.
rtPanel.renderRuntimePanel(null);
assert.equal(rtEl('i-rt-stamp').textContent, 'runtime 未发布');
for (const id of ['i-rt-state-active', 'i-rt-state-max', 'i-rt-ec', 'i-rt-qsa', 'i-rt-free',
  'i-rt-wddm', 'i-kpi-running', 'i-kpi-running-sub'])
  assert.equal(rtEl(id).textContent, '—', `runtime fallback ${id}`);
rtPanel.renderRuntimePanel({});
assert.equal(rtEl('i-rt-stamp').textContent, 'runtime 未发布');
// Partial runtime keeps missing fields as — instead of throwing / inventing numbers.
rtPanel.renderRuntimePanel({ configured_concurrency: 4, available_concurrency_slots: 4 });
assert.match(rtEl('i-rt-stamp').textContent, /^runtime · /);
assert.equal(rtEl('i-rt-ec').textContent, '—');
assert.equal(rtEl('i-rt-qsa').textContent, '—');

// Launch-option text inputs must show recommended defaults / auto, never "undefined": text
// options historically carry the default in slot 4 (arg) while enum/int use slot 5 (def).
const loptsStart = html.indexOf('const LOPTS = [');
const loptsEnd = html.indexOf('function buildOpts()', loptsStart);
assert.ok(loptsStart > 0 && loptsEnd > loptsStart, 'LOPTS block must exist');
const LOPTS = new Function(html.slice(loptsStart, loptsEnd) + '; return LOPTS;')();
const textDefaults = {};
for (const g of LOPTS)
  for (const [flag, desc, type, arg, def] of g.items)
    if (type === 'text') textDefaults[flag] = (def !== undefined) ? def : arg;
assert.equal(textDefaults['--temperature'], '0.6');
assert.equal(textDefaults['--top-p'], '0.95');
assert.equal(textDefaults['--kv-capacity'], 'auto');
assert.equal(textDefaults['--kv-residency-slack-mib'], 'auto');
for (const [flag, value] of Object.entries(textDefaults))
  assert.notEqual(value, undefined, `${flag} must have a real default`);
assert.match(html, /const defaultVal = \(def !== undefined\) \? def : \(type === 'text' \? arg : ''\)/);
assert.match(html, /i\.value=defaultVal/);

console.log('console recipe/hot_set state: ok');
