import type { SceneDef, Act, TokenDef, Kind } from './types';
import { c } from './util';

// --------------------------------------------------------------------------- hero (decorative, loops)
const files = ['model.pkl', 'model.pt', 'model.onnx', 'model.safetensors'];
const eps = ['POST /predict', 'POST /predict/batch', 'POST /predict/async', 'GET /models'];
const heroActs: Act[] = [];
files.forEach((_, i) => {
  heroActs.push({ do: 'spawn', tok: 'w' + i, node: 'f' + i, t: 0.2 + i * 0.4 });
  heroActs.push({ do: 'go', tok: 'w' + i, edge: 'fe' + i, dur: 0.9, t: 0.5 + i * 0.4 });
  heroActs.push({ do: 'drop', tok: 'w' + i, t: 1.45 + i * 0.4 });
});
heroActs.push({ do: 'pulse', node: 'core', t: 2.6 });
heroActs.push({ do: 'spawn', tok: 'r', node: 'e0', t: 3.5 });
heroActs.push({ do: 'go', tok: 'r', edge: 'ce0', rev: true, dur: 1, t: 3.8 });
heroActs.push({ do: 'label', tok: 'r', text: 'result', kind: 'ok', t: 4.8 });
heroActs.push({ do: 'pulse', node: 'core', t: 4.8 });
heroActs.push({ do: 'go', tok: 'r', edge: 'ce0', dur: 1, t: 5.0 });
heroActs.push({ do: 'drop', tok: 'r', t: 6.1 });
export const hero: SceneDef = {
  id: 'hero', mode: 'play', loop: true, bare: true, w: 1000, h: 290,
  label: 'Trained model files go into ServEasy and come out as HTTP endpoints',
  nodes: [
    ...files.map((f, i) => ({ id: 'f' + i, label: f, x: 10, y: 28 + i * 64, w: 215, h: 50, shape: 'pill' as const, icon: 'file' })),
    { id: 'core', label: 'ServEasy', sub: 'auth, routing, jobs, metrics', x: 365, y: 20, w: 270, h: 250, icon: 'layers' },
    ...eps.map((f, i) => ({ id: 'e' + i, label: f, x: 770, y: 28 + i * 64, w: 220, h: 50, icon: i < 3 ? 'bolt' : 'eye' })),
  ],
  edges: [
    ...files.map((_, i) => ({ id: 'fe' + i, from: 'f' + i, to: 'core', how: 'rl' })),
    ...eps.map((_, i) => ({ id: 'ce' + i, from: 'core', to: 'e' + i, how: 'rl' })),
  ],
  tokens: [...files.map((_, i) => ({ id: 'w' + i, label: 'weights', hidden: true })), { id: 'r', label: 'request', hidden: true }],
  steps: [{ title: '', text: '', acts: heroActs }],
};

// --------------------------------------------------------------------------- models folder to registry
const treeLines: [string, number, number][] = [['my_model/', 0, 70], ['v1/', 1, 108], ['definition.py', 2, 146], ['v2/', 1, 184], ['definition.py', 2, 222]];
const treeExtra = treeLines.map(([t, ind, y], i) => `<text class="tree${t.endsWith('.py') ? ' file' : ''}" data-id="tl${i}" data-hidden="1" style="opacity:0" x="${44 + ind * 28}" y="${y}">${t}</text>`).join('');
export const tree: SceneDef = {
  id: 'tree', mode: 'play', w: 1000, h: 300,
  label: 'The models folder becomes the model registry',
  zones: [[10, 8, 330, 284, 'models/'], [450, 8, 540, 284, 'model registry']],
  nodes: [
    { id: 'scan', label: 'scan', x: 358, y: 118, w: 74, h: 44, shape: 'pill' },
    { id: 'echo1', label: 'echo:v1', sub: 'built in', x: 480, y: 56, w: 230, icon: 'box', hidden: true },
    { id: 'echo2', label: 'echo:v2', sub: 'built in', x: 735, y: 56, w: 230, icon: 'box', hidden: true },
    { id: 'my1', label: 'my_model:v1', sub: 'from your folder', x: 480, y: 170, w: 230, icon: 'box', kind: 'ok', hidden: true },
    { id: 'my2', label: 'my_model:v2', sub: 'from your folder', x: 735, y: 170, w: 230, icon: 'box', kind: 'ok', hidden: true },
  ],
  edges: [],
  extra: treeExtra,
  tokens: [{ id: 'k1', label: 'definition.py', hidden: true }, { id: 'k2', label: 'definition.py', hidden: true }],
  steps: [
    { at: ['echo1', 'echo2'], title: 'It starts with two built-in models',
      text: c('infra.registry.models', 'The registry starts with the built-in <code>echo</code> models,') + ' so the server answers a request on the first run.',
      acts: [{ do: 'pop', ids: ['echo1', 'echo2'], stagger: 0.2 }] },
    { at: [], title: 'One folder per model, one subfolder per version',
      text: c('def.discovery', 'Each version is a folder holding a <code>definition.py</code> that exposes <code>MODEL_NAME</code>, <code>MODEL_VERSION</code> and <code>build_pipeline()</code>.'),
      acts: [{ do: 'show', ids: ['tl0', 'tl1', 'tl2', 'tl3', 'tl4'], stagger: 0.3, dur: 0.4 }] },
    { at: ['scan', 'my1', 'my2'], title: 'The server scans it at startup',
      text: 'Then it scans <code>models/&lt;name&gt;/&lt;version&gt;/definition.py</code>. A definition that fails to import is skipped with a warning and the rest still load.',
      acts: [{ do: 'pulse', node: 'scan' },
        { do: 'put', tok: 'k1', node: 'scan', t: 0.2 }, { do: 'spawn', tok: 'k1', t: 0.2 }, { do: 'xy', tok: 'k1', x: 595, y: 202, dur: 0.9, t: 0.5 }, { do: 'drop', tok: 'k1', t: 1.4 }, { do: 'pop', ids: ['my1'], t: 1.2 },
        { do: 'put', tok: 'k2', node: 'scan', t: 0.9 }, { do: 'spawn', tok: 'k2', t: 0.9 }, { do: 'xy', tok: 'k2', x: 850, y: 202, dur: 1.0, t: 1.2 }, { do: 'drop', tok: 'k2', t: 2.2 }, { do: 'pop', ids: ['my2'], t: 2.0 }] },
  ],
};

// --------------------------------------------------------------------------- routing strategies
function stream(prefix: string, n: number, from: string, edgeOf: (i: number) => string, dest: (i: number) => string, step: number): Act[] {
  const acts: Act[] = [];
  for (let i = 0; i < n; i++) {
    const t = i * step;
    acts.push({ do: 'spawn', tok: prefix + i, node: from, t });
    acts.push({ do: 'go', tok: prefix + i, edge: edgeOf(i), dur: 0.75, t: t + 0.2 });
    acts.push({ do: 'drop', tok: prefix + i, t: t + 0.98 });
    acts.push({ do: 'pulse', node: dest(i), t: t + 0.9 });
  }
  return acts;
}
const stTokens: TokenDef[] = [...Array(6)].map((_, i) => ({ id: 's' + i, label: '', hidden: true }));
const caTokens: TokenDef[] = [...Array(10)].map((_, i) => ({ id: 'c' + i, label: '', hidden: true, kind: (i === 6 ? 'warn' : 'info') as Kind }));
const abIds = ['a', 'b', 'a', 'c', 'a', 'b'];
const abToV2 = (id: string) => id === 'b';
const abTokens: TokenDef[] = abIds.map((id, i) => ({ id: 'x' + i, label: id, hidden: true, kind: (abToV2(id) ? 'warn' : 'info') as Kind }));
export const strategies: SceneDef = {
  id: 'strategies', mode: 'play', w: 1000, h: 300,
  label: 'How static, canary and A/B routing send requests to versions',
  zones: [[10, 8, 310, 284, 'static'], [345, 8, 310, 284, 'canary'], [680, 8, 310, 284, 'A/B']],
  nodes: [
    { id: 's_req', label: 'request', x: 28, y: 122, w: 112, h: 56 },
    { id: 's_v1', label: 'v1', sub: 'everything', x: 190, y: 107, w: 112, h: 86, kind: 'ok' },
    { id: 'c_req', label: 'request', x: 363, y: 122, w: 112, h: 56 },
    { id: 'c_v1', label: 'v1', sub: 'primary', x: 528, y: 58, w: 112, h: 72, kind: 'ok' },
    { id: 'c_v2', label: 'v2', sub: 'canary', x: 528, y: 172, w: 112, h: 72, kind: 'warn' },
    { id: 'a_req', label: 'request ID', x: 698, y: 122, w: 112, h: 56 },
    { id: 'a_v1', label: 'v1', x: 868, y: 58, w: 108, h: 72, kind: 'ok' },
    { id: 'a_v2', label: 'v2', x: 868, y: 172, w: 108, h: 72, kind: 'warn' },
  ],
  edges: [
    { id: 's1', from: 's_req', to: 's_v1', how: 'rl' },
    { id: 'c1', from: 'c_req', to: 'c_v1', how: 'rl' }, { id: 'c2', from: 'c_req', to: 'c_v2', how: 'rl' },
    { id: 'a1', from: 'a_req', to: 'a_v1', how: 'rl' }, { id: 'a2', from: 'a_req', to: 'a_v2', how: 'rl' },
  ],
  tokens: [...stTokens, ...caTokens, ...abTokens],
  steps: [
    { at: ['s_req', 's_v1'], title: 'static: everyone gets one version',
      text: c('route.defaults', 'A static rule names one version. To promote a new one, change the line.'),
      acts: stream('s', 6, 's_req', () => 's1', () => 's_v1', 0.45) },
    { at: ['c_req', 'c_v1', 'c_v2'], title: 'canary: a small slice tests the new version',
      text: c('route.canary.offbyone', 'Each request is a random draw, and the canary gets <strong>one point less</strong> than <code>canary_percent</code>: 10 gives about 9 percent.'),
      acts: stream('c', 10, 'c_req', (i) => (i === 6 ? 'c2' : 'c1'), (i) => (i === 6 ? 'c_v2' : 'c_v1'), 0.42) },
    { at: ['a_req', 'a_v1', 'a_v2'], title: 'A/B: the same ID always lands on the same side',
      text: c('route.ab.sticky', 'The version comes from a SHA-256 hash of the request ID, so a stable <code>X-Request-ID</code> keeps a user on one version.') + ' ' + c('route.ab.shortfall', 'Weights that add up to less than 100 make some requests fail.'),
      acts: stream('x', 6, 'a_req', (i) => (abToV2(abIds[i]) ? 'a2' : 'a1'), (i) => (abToV2(abIds[i]) ? 'a_v2' : 'a_v1'), 0.6) },
  ],
};

// --------------------------------------------------------------------------- sync versus async timeline
const lane = (y: number, label: string) => `<line class="lane" x1="140" y1="${y}" x2="985" y2="${y}"/><text class="lanel" x="128" y="${y + 4}">${label}</text>`;
const bar = (id: string, x: number, y: number, w: number, label: string, kind: string) =>
  `<g class="bar ${kind}" data-id="${id}" data-hidden="1" style="opacity:0"><rect x="${x}" y="${y - 14}" width="${w}" height="28" rx="8"/><text x="${x + w / 2}" y="${y + 4}">${label}</text></g>`;
const tlExtra =
  `<text class="sec" x="15" y="26">Synchronous: POST /predict</text><text class="sec" x="15" y="246">Asynchronous: POST /predict/async</text>` +
  lane(78, 'you') + lane(130, 'server') + lane(182, 'another user') + lane(300, 'you') + lane(352, 'server') + lane(404, 'worker') +
  bar('sy', 240, 78, 470, 'your app waits for the whole prediction', 'warn') + bar('ss', 270, 130, 410, 'model runs', 'ok') +
  bar('so', 300, 182, 380, 'a second request waits behind it', 'bad') +
  bar('asa', 240, 352, 52, 'accept', 'ok') + bar('free', 300, 300, 440, 'your app keeps doing other work', 'soft') + bar('work', 350, 404, 400, 'model runs on its own', 'ok');
export const timeline: SceneDef = {
  id: 'timeline', mode: 'pin', scroll: 90, w: 1000, h: 440,
  label: 'Timeline of a synchronous call against an asynchronous job',
  nodes: [], edges: [], extra: tlExtra,
  tokens: [
    { id: 'jid', label: 'job_id', kind: 'ok', hidden: true },
    { id: 'p1', label: 'poll', hidden: true }, { id: 'p2', label: 'poll', hidden: true }, { id: 'p3', label: 'poll', hidden: true },
    { id: 'res', label: 'succeeded', kind: 'ok', hidden: true },
  ],
  steps: [
    { title: 'Synchronous: you wait',
      text: c('exec.sync.blocks', 'The handler waits for the result on the server’s event loop, so a slow model holds up every other request in the same process.'),
      acts: [{ do: 'grow', id: 'sy', dur: 1.8 }, { do: 'grow', id: 'ss', dur: 1.4, t: 0.3 }, { do: 'grow', id: 'so', dur: 1.4, t: 0.5 }] },
    { title: 'Asynchronous: submit returns at once',
      text: c('api.async.submit', 'The server answers right away with <code>200</code> and a <code>job_id</code>.') + ' The model has not run yet.',
      acts: [{ do: 'grow', id: 'asa', dur: 0.5 }, { do: 'put', tok: 'jid', x: 270, y: 352, t: 0.4 }, { do: 'spawn', tok: 'jid', t: 0.5 }, { do: 'xy', tok: 'jid', x: 270, y: 300, dur: 0.8, t: 0.9 }] },
    { title: 'The worker runs it while you keep working',
      text: 'Poll <code>GET /predict/async/{job_id}</code> whenever you like. ' + c('job.store', 'With Redis the worker is a separate process; without it, an in-process task.'),
      acts: [{ do: 'drop', tok: 'jid' }, { do: 'grow', id: 'free', dur: 1.6, t: 0.2 }, { do: 'grow', id: 'work', dur: 2.2, t: 0.2 },
        ...[0, 1, 2].flatMap((k): Act[] => {
          const x = 420 + k * 130, t = 0.8 + k * 0.7;
          return [{ do: 'put', tok: 'p' + (k + 1), x, y: 300, t }, { do: 'spawn', tok: 'p' + (k + 1), t }, { do: 'xy', tok: 'p' + (k + 1), x, y: 352, dur: 0.4, t: t + 0.4 }, { do: 'drop', tok: 'p' + (k + 1), t: t + 0.9 }];
        })] },
    { title: 'The result is waiting',
      text: 'The status turns <code>succeeded</code> and the next poll returns the <code>result</code>.',
      acts: [{ do: 'put', tok: 'res', x: 760, y: 404 }, { do: 'spawn', tok: 'res' }, { do: 'xy', tok: 'res', x: 800, y: 300, dur: 1.1, t: 0.4 }] },
  ],
};

// --------------------------------------------------------------------------- observability
export const observe: SceneDef = {
  id: 'observe', mode: 'play', w: 1000, h: 330,
  label: 'What the API emits: metrics, logs and traces, and where each goes',
  nodes: [
    { id: 'api', label: 'API server', sub: 'ServEasy', x: 15, y: 120, w: 205, h: 84, icon: 'server', kind: 'ok' },
    { id: 'm1', label: '/metrics', sub: 'Prometheus text', x: 290, y: 20, w: 200, icon: 'chart' },
    { id: 'm2', label: 'Prometheus', sub: 'scrapes it', x: 520, y: 20, w: 200, icon: 'search' },
    { id: 'm3', label: 'Grafana', sub: 'dashboard', x: 750, y: 20, w: 200, icon: 'activity' },
    { id: 'l1', label: 'JSON logs', sub: 'stdout', x: 290, y: 130, w: 200, icon: 'terminal' },
    { id: 'l2', label: 'events.db', sub: 'SQLite', x: 520, y: 130, w: 200, icon: 'db' },
    { id: 'l3', label: 'logs command', sub: 'you query it', x: 750, y: 130, w: 200, icon: 'search' },
    { id: 't1', label: 'OpenTelemetry', sub: 'only if configured', x: 290, y: 240, w: 200, icon: 'activity' },
    { id: 't2', label: 'Your collector', sub: 'OTLP over gRPC', x: 520, y: 240, w: 200, icon: 'globe' },
  ],
  edges: [
    { id: 'o1', from: 'api', to: 'm1', how: 'rl' }, { id: 'o2', from: 'm1', to: 'm2' }, { id: 'o3', from: 'm2', to: 'm3' },
    { id: 'o4', from: 'api', to: 'l1', how: 'rl' }, { id: 'o5', from: 'l1', to: 'l2' }, { id: 'o6', from: 'l2', to: 'l3' },
    { id: 'o7', from: 'api', to: 't1', how: 'rl' }, { id: 'o8', from: 't1', to: 't2' },
  ],
  tokens: [{ id: 'mt', label: 'counters', hidden: true }, { id: 'lt', label: 'log line', kind: 'warn', hidden: true }, { id: 'tt', label: 'span', kind: 'ok', hidden: true }],
  steps: [
    { at: ['api', 'm1', 'm2', 'm3'], title: 'Metrics',
      text: c('obs.metrics', 'Request, error and latency metrics are served in Prometheus format at <code>/metrics</code>,') + ' ' + c('obs.metrics.syncOnly', 'for synchronous requests only.'),
      acts: [{ do: 'spawn', tok: 'mt', node: 'api' }, { do: 'go', tok: 'mt', edge: 'o1', t: 0.4 }, { do: 'go', tok: 'mt', edge: 'o2', t: 1.4 }, { do: 'go', tok: 'mt', edge: 'o3', t: 2.3 }, { do: 'drop', tok: 'mt', t: 3.2 }] },
    { at: ['api', 'l1', 'l2', 'l3'], title: 'Logs',
      text: c('obs.logsinks', 'Logs are JSON on stdout. Outside production every event is also stored in a SQLite file that the <code>logs</code> command reads.'),
      acts: [{ do: 'spawn', tok: 'lt', node: 'api' }, { do: 'go', tok: 'lt', edge: 'o4', t: 0.4 }, { do: 'go', tok: 'lt', edge: 'o5', t: 1.4 }, { do: 'go', tok: 'lt', edge: 'o6', t: 2.3 }, { do: 'drop', tok: 'lt', t: 3.2 }] },
    { at: ['api', 't1', 't2'], title: 'Traces',
      text: c('obs.tracing', 'Traces are exported over OTLP/gRPC only when <code>OTEL_EXPORTER_OTLP_ENDPOINT</code> is set, for synchronous single predictions.'),
      acts: [{ do: 'spawn', tok: 'tt', node: 'api' }, { do: 'go', tok: 'tt', edge: 'o7', t: 0.4 }, { do: 'go', tok: 'tt', edge: 'o8', t: 1.4 }, { do: 'drop', tok: 'tt', t: 2.4 }] },
  ],
};

// --------------------------------------------------------------------------- keys, scopes, routes
export const auth: SceneDef = {
  id: 'auth', mode: 'play', w: 1000, h: 330,
  label: 'An API key maps to a tenant and scopes, and scopes open routes',
  nodes: [
    { id: 'key', label: 'API key', sub: 'X-API-Key header', x: 15, y: 133, w: 170, icon: 'key' },
    { id: 'tenant', label: 'Tenant', sub: 'from API_KEYS', x: 225, y: 133, w: 170, icon: 'user' },
    { id: 'sc_p', label: 'predict', sub: 'scope', x: 445, y: 28, w: 150, icon: 'lock' },
    { id: 'sc_r', label: 'read_models', sub: 'scope', x: 445, y: 133, w: 150, icon: 'lock' },
    { id: 'sc_a', label: 'admin', sub: 'scope', x: 445, y: 238, w: 150, icon: 'lock' },
    { id: 'r_p', label: '/predict/*', sub: 'also batch and async', x: 665, y: 28, w: 320, icon: 'bolt' },
    { id: 'r_r', label: '/models', sub: 'the model list', x: 665, y: 133, w: 320, icon: 'box' },
    { id: 'r_a', label: '/admin/* and /debug/*', sub: 'reload, memory, loaded', x: 665, y: 238, w: 320, icon: 'shield' },
  ],
  edges: [
    { id: 'k1', from: 'key', to: 'tenant' },
    { id: 'sp', from: 'tenant', to: 'sc_p', how: 'rl' }, { id: 'sr', from: 'tenant', to: 'sc_r', how: 'rl' }, { id: 'sa', from: 'tenant', to: 'sc_a', how: 'rl' },
    { id: 'rp', from: 'sc_p', to: 'r_p' }, { id: 'rr', from: 'sc_r', to: 'r_r' }, { id: 'ra', from: 'sc_a', to: 'r_a' },
  ],
  badges: [
    { id: 'b401', node: 'tenant', text: '401' }, { id: 'b403', node: 'sc_a', text: '403' }, { id: 'b500', node: 'sc_r', text: '500, a known bug', kind: 'warn' },
  ],
  tokens: [
    { id: 'me', label: 'dev-key', at: 'key' }, { id: 'g1', label: 'unknown key', kind: 'bad', hidden: true },
    { id: 'g2', label: 'no admin scope', kind: 'bad', hidden: true }, { id: 'g3', label: 'no read_models', kind: 'bad', hidden: true },
  ],
  steps: [
    { at: ['key', 'tenant'], title: 'A key identifies a tenant',
      text: c('auth.format', 'Each <code>API_KEYS</code> entry is <code>key:tenant:scope,scope</code>.') + ' The tenant is what rate limits and metrics are counted against.',
      acts: [{ do: 'go', tok: 'me', edge: 'k1' }, { do: 'label', tok: 'me', text: 'tenant_a', t: 0.9 }, { do: 'pulse', node: 'tenant', t: 0.9 }] },
    { at: ['tenant', 'sc_p', 'r_p'], title: 'Scopes open routes',
      text: c('api.routes', 'With the <code>predict</code> scope the prediction routes are open.') + ' ' + c('api.public', 'No key is needed for <code>/health</code>, <code>/ready</code>, <code>/metrics</code>, <code>/docs</code> and <code>/playground</code>.'),
      acts: [{ do: 'go', tok: 'me', edge: 'sp' }, { do: 'go', tok: 'me', edge: 'rp', t: 1.0 }, { do: 'label', tok: 'me', text: '200', kind: 'ok', t: 1.9 }] },
    { at: ['key', 'tenant'], title: 'An unknown key is stopped first',
      text: c('api.auth.401', 'A missing or unknown key gets <code>401</code>.'),
      acts: [{ do: 'spawn', tok: 'g1', node: 'key' }, { do: 'go', tok: 'g1', edge: 'k1', t: 0.4 }, { do: 'reject', tok: 'g1', t: 1.3 }, { do: 'badge', id: 'b401', fade: 1.6, t: 1.3 }] },
    { at: ['tenant', 'sc_a'], title: 'Admin routes need the admin scope',
      text: c('api.scope.admin', 'Without <code>admin</code>, <code>/admin/*</code> and <code>/debug/*</code> answer <code>403</code>.'),
      acts: [{ do: 'spawn', tok: 'g2', node: 'tenant' }, { do: 'go', tok: 'g2', edge: 'sa', t: 0.4 }, { do: 'reject', tok: 'g2', t: 1.3 }, { do: 'badge', id: 'b403', fade: 1.6, t: 1.3 }] },
    { at: ['tenant', 'sc_r'], title: 'A missing predict or read_models scope',
      text: c('api.scope.500', 'The server should answer <code>403</code> but answers <code>500</code>. This is a known bug.'),
      acts: [{ do: 'spawn', tok: 'g3', node: 'tenant' }, { do: 'go', tok: 'g3', edge: 'sr', t: 0.4 }, { do: 'reject', tok: 'g3', t: 1.3 }, { do: 'badge', id: 'b500', fade: 2.0, t: 1.3 }] },
  ],
};

// --------------------------------------------------------------------------- status codes
const codes: [string, Kind, string][] = [
  ['200', 'ok', 'success'], ['400', 'warn', 'unknown model or version'], ['401', 'warn', 'missing or unknown key'], ['403', 'warn', 'no admin scope'], ['404', 'warn', 'unknown async job'],
  ['413', 'warn', 'body over 1,000,000 bytes'], ['422', 'warn', 'body fails the schema'], ['429', 'warn', 'rate limit hit'], ['500', 'bad', 'several causes, see below'], ['503', 'bad', 'not ready yet'],
];
export const status: SceneDef = {
  id: 'status', mode: 'play', bare: true, w: 1000, h: 196,
  label: 'The status codes the API returns',
  nodes: codes.map(([code, kind, sub], i) => ({ id: 'c' + code, label: code, sub, kind, x: 8 + (i % 5) * 197, y: 8 + Math.floor(i / 5) * 96, w: 189, h: 84 })),
  edges: [], tokens: [],
  steps: [{ title: '', text: '', acts: [{ do: 'pop', ids: codes.map(([code]) => 'c' + code), stagger: 0.09 }] }],
};
