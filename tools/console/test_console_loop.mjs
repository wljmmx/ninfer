// DOM/JS contract test for the console Loop depth dropdown (no browser required).
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const html = fs.readFileSync(path.join(here, 'console.html'), 'utf8');
assert.match(html, /<select id="ctlLoopSelect"[^>]*onchange="setLoopDepth\(this\.value\)"/);
assert.doesNotMatch(html, /id="ctlLoopBtn"/);
// The page documents the API-only per-request override; it must not pretend to send prompts.
assert.match(html, /请求级 <code>loop_passes<\/code>/);
assert.match(html, /\/v1\/chat\/completions/);
// The engine discovers/adopts a loop adapter itself; there is no startup-env instruction in the UI.
assert.doesNotMatch(html, /NINFER_LOOP_ADAPTER/);
assert.doesNotMatch(html, /启动加 NINFER_LOOP/);
const start = html.indexOf('function engLoop()');
const end = html.indexOf('function freezeText(', start);
assert.ok(start > 0 && end > start, 'loop control JS block must exist');
const block = html.slice(start, end);

const select = { dataset: {}, style: {}, disabled: true, innerHTML: '', value: '' };
const label = { textContent: '' };
const feeds = [];
const calls = [];
let nextLoop = null;
let stateLoop = null;

globalThis.document = {
  getElementById(id) {
    if (id === 'ctlLoopSelect') return select;
    if (id === 'ctlLoopState') return label;
    return null;
  },
};
globalThis.ENGINE = { loop: null, info: {} };
globalThis.feedAdd = (...args) => feeds.push(args);
globalThis.fetch = async (url, opts = {}) => {
  if (url === '/api/control/loop') {
    calls.push({ url, body: JSON.parse(opts.body) });
    const loop = nextLoop;
    return { ok: true, status: 200, json: async () => ({ ok: true, loop }) };
  }
  if (url === '/api/control/state') {
    return { ok: true, status: 200, json: async () => ({ loop: stateLoop }) };
  }
  throw new Error('unexpected fetch ' + url);
};
const { syncLoopSelect, setLoopDepth } =
  new Function(block + '; return { syncLoopSelect, setLoopDepth };')();

// Unloaded: disabled, off.
syncLoopSelect();
assert.equal(select.disabled, true);
assert.equal(select.value, 'off');
assert.equal(label.textContent, '未加载');

// Loaded auto with dynamic available list: auto -> default T=2, and all advertised levels.
ENGINE.loop = {
  loaded: true, mode: 'auto', active_passes: 2, passes: 2, max_passes: 8,
  available_passes: [2, 3, 4, 8],
};
syncLoopSelect();
assert.equal(select.disabled, false);
assert.equal(select.value, 'auto');
assert.match(select.innerHTML, /value="auto"/);
assert.match(select.innerHTML, /value="off"/);
for (const t of [2, 3, 4, 8]) assert.match(select.innerHTML, new RegExp(`value="t${t}"`));
assert.doesNotMatch(select.innerHTML, /value="t5"/);
assert.equal(label.textContent, '自动 → T=2');

// Explicit T4: POST passes=4 (legacy integer form), selected value persists.
nextLoop = { loaded: true, mode: 't4', active_passes: 4, passes: 2, max_passes: 8, available_passes: [2, 3, 4, 8] };
await setLoopDepth('t4');
assert.deepEqual(calls.at(-1).body, { passes: 4 });
assert.equal(select.value, 't4');
assert.equal(select.disabled, false, 'a successful write must leave the loaded switch usable');
assert.equal(label.textContent, 'T=4');

// Auto: POST mode=auto, server resolves to default T=2; dropdown keeps "auto" (not t2).
nextLoop = { loaded: true, mode: 'auto', active_passes: 2, passes: 2, max_passes: 8, available_passes: [2, 3, 4, 8] };
await setLoopDepth('auto');
assert.deepEqual(calls.at(-1).body, { mode: 'auto' });
assert.equal(select.value, 'auto');
assert.equal(label.textContent, '自动 → T=2');

// Off: POST mode=off.
nextLoop = { loaded: true, mode: 'off', active_passes: 1, passes: 2, max_passes: 8, available_passes: [2, 3, 4, 8] };
await setLoopDepth('off');
assert.deepEqual(calls.at(-1).body, { mode: 'off' });
assert.equal(select.value, 'off');
assert.equal(label.textContent, '关闭 · T=1');

// Refresh keeps an explicit t3 and rebuilds when the server advertises a narrower list.
ENGINE.loop = {
  loaded: true, mode: 't3', active_passes: 3, passes: 2, max_passes: 3,
  available_passes: [2, 3],
};
ENGINE.info.loop = ENGINE.loop;
syncLoopSelect();
assert.equal(select.value, 't3');
assert.match(select.innerHTML, /value="t3"/);
assert.doesNotMatch(select.innerHTML, /value="t4"/);

// Restart transition: loaded -> unloaded (during engine restart) -> loaded again with the SAME
// available_passes list. The cached option list must be rebuilt, otherwise the enabled dropdown
// has no auto/tN options to pick and the switch is effectively unusable.
ENGINE.loop = {
  loaded: true, mode: 'auto', active_passes: 2, passes: 2, max_passes: 8,
  available_passes: [2, 3, 4, 8],
};
ENGINE.info.loop = ENGINE.loop;
syncLoopSelect();
assert.equal(select.disabled, false);
ENGINE.loop = null;
ENGINE.info.loop = null;
syncLoopSelect();
assert.equal(select.disabled, true);
assert.equal(label.textContent, '未加载');
assert.doesNotMatch(label.textContent, /NINFER_LOOP_ADAPTER/);
ENGINE.loop = {
  loaded: true, mode: 't4', active_passes: 4, passes: 2, max_passes: 8,
  available_passes: [2, 3, 4, 8],
};
ENGINE.info.loop = ENGINE.loop;
syncLoopSelect();
assert.equal(select.disabled, false, 'loop switch must be usable after the adapter reloads');
assert.match(select.innerHTML, /value="auto"/);
assert.match(select.innerHTML, /value="t4"/);
assert.equal(select.value, 't4');

// Unloaded write: the failure hint must not ask the operator for a startup env var.
feeds.length = 0;
ENGINE.loop = null;
ENGINE.info.loop = null;
await setLoopDepth('auto');
assert.equal(feeds.length, 1);
assert.match(feeds[0][0], /未加载/);
assert.doesNotMatch(feeds[0][0], /NINFER_LOOP_ADAPTER/);

console.log('console loop dropdown: ok');
