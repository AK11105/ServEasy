import fs from 'node:fs';
import path from 'node:path';

export const GROUPS: [string, string[]][] = [
  ['Learn', ['index', 'start', 'how-it-works']],
  ['Guides', ['serve-a-model', 'traffic', 'async', 'production', 'observe']],
  ['Reference', ['api', 'cli', 'config']],
  ['Help', ['help']],
];

export const BASE = '/ServEasy';
/** make relative page/asset links absolute, so they work from /ServEasy, /ServEasy/ and /ServEasy/x.html alike */
export const withBase = (html: string) =>
  html.replace(/(href|src)=(\\?["'])(?!https?:|mailto:|#|\/|data:)([^"'\\#]+\.(?:html|svg|js))(#[^"'\\]*)?\2/g, (_m, a, q, f, h) => `${a}=${q}${BASE}/${f}${h ?? ''}${q}`);

export type Segment = { html: string } | { scene: string };
export interface Page {
  id: string; meta: Record<string, string>; segments: Segment[]; body: string;
  toc: { level: number; id: string; text: string }[];
}

const stripTags = (s: string) => s.replace(/<[^>]+>/g, '');
const decode = (s: string) => s.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, '&');
const slug = (s: string) => decode(stripTags(s)).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '');

function addAnchors(body: string) {
  const toc: Page['toc'] = [], seen = new Set<string>();
  const out = body.replace(/<h([23])([^>]*)>([\s\S]*?)<\/h\1>/g, (_m, level, attrs, inner) => {
    const idm = attrs.match(/id="([^"]+)"/);
    let id = idm ? idm[1] : slug(inner);
    const base = id; let n = 2;
    while (seen.has(id)) id = `${base}-${n++}`;
    seen.add(id);
    toc.push({ level: +level, id, text: stripTags(inner) });
    const a = idm ? attrs : `${attrs} id="${id}"`;
    return `<h${level}${a}>${inner}<a class="anchor" href="#${id}" aria-label="Link to this section">#</a></h${level}>`;
  });
  return { body: out, toc };
}

let cache: Page[] | null = null;
export function loadPages(): Page[] {
  if (cache) return cache;
  const dir = path.resolve(process.cwd(), 'content/pages');
  const pages: Page[] = fs.readdirSync(dir).filter((f) => f.endsWith('.html')).sort().map((f) => {
    const raw = fs.readFileSync(path.join(dir, f), 'utf-8').replace(/\r\n/g, '\n');
    const m = raw.match(/^---\n([\s\S]*?)\n---\n([\s\S]*)$/);
    if (!m) throw new Error(`${f}: missing front matter`);
    const meta: Record<string, string> = {};
    for (const line of m[1].split('\n')) { const i = line.indexOf(':'); if (i > 0) meta[line.slice(0, i).trim()] = line.slice(i + 1).trim(); }
    const { body, toc } = addAnchors(m[2]);
    const segments: Segment[] = [];
    let last = 0;
    for (const t of body.matchAll(/\{\{scene:([\w-]+)\}\}/g)) {
      if (t.index! > last) segments.push({ html: body.slice(last, t.index) });
      segments.push({ scene: t[1] });
      last = t.index! + t[0].length;
    }
    if (last < body.length) segments.push({ html: body.slice(last) });
    return { id: f.replace(/\.html$/, ''), meta, segments, body, toc };
  });
  const ordered = GROUPS.flatMap(([, ids]) => ids);
  for (const p of pages) if (!ordered.includes(p.id)) throw new Error(`page ${p.id} is not in GROUPS`);
  for (const id of ordered) if (!pages.find((p) => p.id === id)) throw new Error(`GROUPS lists ${id} but the page does not exist`);
  cache = ordered.map((id) => pages.find((p) => p.id === id)!);
  return cache;
}

export function textOf(fragment: string) {
  return decode(fragment.replace(/<(script|style|svg)\b[\s\S]*?<\/\1>/g, ' ').replace(/<[^>]+>/g, ' ')).replace(/\s+/g, ' ').trim();
}

export function searchIndex() {
  const out: { p: string; t: string; h: string; a: string; x: string }[] = [];
  for (const pg of loadPages()) {
    const body = pg.body.replace(/\{\{scene:[\w-]+\}\}/g, '');
    const parts = body.split(/(<h[23][^>]*id="[^"]+"[\s\S]*?<\/h[23]>)/);
    const first = textOf(parts[0]);
    if (first) out.push({ p: pg.id + '.html', t: pg.meta.title, h: pg.meta.title, a: '', x: first.slice(0, 600) });
    for (let j = 1; j < parts.length; j += 2) {
      const id = parts[j].match(/id="([^"]+)"/)![1];
      const h = textOf(parts[j]).replace(/#$/, '').trim();
      out.push({ p: pg.id + '.html', t: pg.meta.title, h, a: '#' + id, x: textOf(parts[j + 1] ?? '').slice(0, 600) });
    }
  }
  return out;
}
