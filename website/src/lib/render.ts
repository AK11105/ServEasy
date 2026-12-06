import type { SceneDef, NodeDef } from '../scenes/types';
import { ICONS } from '../scenes/icons';

export const NW = 170, NH = 64;
export const tokW = (label: string) => label === '' ? 14 : Math.max(38, Math.round(label.length * 7 + 20));
const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

type P = [number, number];
const dims = (n: NodeDef) => ({ w: n.w ?? NW, h: n.h ?? NH });
export const centre = (n: NodeDef): P => { const { w } = dims(n); return [n.x + w / 2, n.y - 13]; }; // where a token perches: on the card's top edge
function anchor(n: NodeDef, side: string): P {
  const { w, h } = dims(n);
  return ({ l: [n.x, n.y + h / 2], r: [n.x + w, n.y + h / 2], t: [n.x + w / 2, n.y], b: [n.x + w / 2, n.y + h] } as Record<string, P>)[side];
}

export function edgePts(a: NodeDef, b: NodeDef, how = 'auto'): P[] {
  if (how === 'auto') {
    if (Math.abs(a.y - b.y) < 4) how = b.x > a.x ? 'rl' : 'lr';
    else how = b.y > a.y ? 'bt' : 'tb';
  }
  const s = anchor(a, how[0]), e = anchor(b, how[1]);
  const sv = 'tb'.includes(how[0]), ev = 'tb'.includes(how[1]);
  if (sv && ev) {
    if (Math.abs(s[0] - e[0]) < 4) return [s, e];
    const my = (s[1] + e[1]) / 2; return [s, [s[0], my], [e[0], my], e];
  }
  if (!sv && !ev) {
    if (Math.abs(s[1] - e[1]) < 4) return [s, e];
    const mx = (s[0] + e[0]) / 2; return [s, [mx, s[1]], [mx, e[1]], e];
  }
  if (sv && !ev) return [s, [s[0], e[1]], e];
  return [s, [e[0], s[1]], e];
}

/** polyline with rounded corners */
export function pathD(pts: P[], r = 12): string {
  let d = `M${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)}`;
  for (let i = 1; i < pts.length - 1; i++) {
    const [px, py] = pts[i - 1], [cx, cy] = pts[i], [nx, ny] = pts[i + 1];
    const l1 = Math.hypot(cx - px, cy - py), l2 = Math.hypot(nx - cx, ny - cy);
    const rr = Math.min(r, l1 / 2, l2 / 2);
    const ax = cx - ((cx - px) / l1) * rr, ay = cy - ((cy - py) / l1) * rr;
    const bx = cx + ((nx - cx) / l2) * rr, by = cy + ((ny - cy) / l2) * rr;
    d += ` L${ax.toFixed(1)} ${ay.toFixed(1)} Q${cx.toFixed(1)} ${cy.toFixed(1)} ${bx.toFixed(1)} ${by.toFixed(1)}`;
  }
  const last = pts[pts.length - 1];
  return d + ` L${last[0].toFixed(1)} ${last[1].toFixed(1)}`;
}

function labelPos(pts: P[]): P {
  let best = 0, bl = -1;
  for (let i = 0; i < pts.length - 1; i++) {
    const l = Math.abs(pts[i][0] - pts[i + 1][0]) + Math.abs(pts[i][1] - pts[i + 1][1]);
    if (l > bl) { bl = l; best = i; }
  }
  return [(pts[best][0] + pts[best + 1][0]) / 2, (pts[best][1] + pts[best + 1][1]) / 2 - 8];
}

function icon(name: string, cx: number, cy: number): string {
  const d = ICONS[name]; if (!d) return '';
  return `<g class="ico" transform="translate(${cx - 9} ${cy - 9}) scale(.75)"><path d="${d}"/></g>`;
}

function node(n: NodeDef): string {
  const { w, h } = dims(n);
  const rx = n.shape === 'pill' ? h / 2 : 14;
  let s = `<g class="n${n.dim ? ' dim' : ''}${n.kind ? ' k-' + n.kind : ''}" data-id="${n.id}"${n.hidden ? ' style="opacity:0" data-hidden="1"' : ''}><rect class="nb" x="${n.x}" y="${n.y}" width="${w}" height="${h}" rx="${rx}"/>`;
  const hasIcon = !!n.icon && !!ICONS[n.icon];
  let tx = n.x + w / 2, anchorAttr = 'middle';
  if (hasIcon) {
    s += `<circle class="nic" cx="${n.x + 26}" cy="${n.y + h / 2}" r="15"/>` + icon(n.icon!, n.x + 26, n.y + h / 2);
    tx = n.x + 50; anchorAttr = 'start';
  }
  if (n.sub) {
    s += `<text class="nt" x="${tx}" y="${n.y + h / 2 - 3}" text-anchor="${anchorAttr}">${esc(n.label)}</text><text class="ns" x="${tx}" y="${n.y + h / 2 + 14}" text-anchor="${anchorAttr}">${esc(n.sub)}</text>`;
  } else {
    s += `<text class="nt" x="${tx}" y="${n.y + h / 2 + 5}" text-anchor="${anchorAttr}">${esc(n.label)}</text>`;
  }
  return s + '</g>';
}

export function renderSvg(sc: SceneDef): string {
  const nodes = Object.fromEntries(sc.nodes.map((n) => [n.id, n]));
  const o: string[] = [];
  o.push(`<svg viewBox="0 0 ${sc.w} ${sc.h}" role="img" aria-label="${esc(sc.label)}" preserveAspectRatio="xMidYMid meet">`);
  o.push(`<defs><marker id="mk-${sc.id}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 1L9 5L0 9z" class="mk"/></marker></defs>`);
  for (const z of sc.zones ?? []) o.push(`<rect class="zone" x="${z[0]}" y="${z[1]}" width="${z[2]}" height="${z[3]}" rx="16"/><text class="zl" x="${z[0] + 14}" y="${z[1] + 22}">${esc(z[4])}</text>`);

  // edges: base line, glowing trace (drawn by the animation) and an invisible path the tokens ride
  for (const e of sc.edges) {
    const a = nodes[e.from], b = nodes[e.to];
    if (!a || !b) throw new Error(`scene ${sc.id}: edge ${e.id} references a missing node`);
    const pts = edgePts(a, b, e.how);
    const d = pathD(pts);
    const hidden = e.hidden ? ' style="opacity:0" data-hidden="1"' : '';
    o.push(`<g class="e" data-id="${e.id}"${hidden}><path class="eb${e.dashed ? ' dash' : ''}" d="${d}" marker-end="url(#mk-${sc.id})"/><path class="et" data-trace="${e.id}" d="${d}"/>`);
    const full: P[] = [centre(a), ...pts, centre(b)];
    o.push(`<path class="ride" data-ride="${e.id}" d="${pathD(full, 10)}"/>`);
    if (e.label) { const [lx, ly] = labelPos(pts); o.push(`<text class="el" x="${lx.toFixed(0)}" y="${ly.toFixed(0)}">${esc(e.label)}</text>`); }
    o.push('</g>');
  }
  for (const n of sc.nodes) o.push(node(n));
  if (sc.extra) o.push(sc.extra);
  for (const b of sc.badges ?? []) {
    const n = nodes[b.node]; const { w } = dims(n);
    const bw = Math.max(40, b.text.length * 8 + 18);
    const cx = n.x + w - 8 + (b.dx ?? 0), cy = n.y - 4 + (b.dy ?? 0);
    o.push(`<g class="bdg k-${b.kind ?? 'bad'}" data-id="${b.id}" style="opacity:0" data-hidden="1"><rect x="${cx - bw / 2}" y="${cy - 12}" width="${bw}" height="24" rx="12"/><text x="${cx}" y="${cy + 5}">${esc(b.text)}</text></g>`);
  }
  for (const t of sc.tokens) {
    const w = tokW(t.label);
    const [cx, cy] = t.at ? centre(nodes[t.at]) : [0, 0];
    o.push(`<g class="tok k-${t.kind ?? 'info'}" data-id="${t.id}" data-x="${cx}" data-y="${cy}" style="opacity:${t.hidden ? 0 : 1}"><rect x="${-w / 2}" y="${t.label === '' ? -7 : -13}" width="${w}" height="${t.label === '' ? 14 : 26}" rx="${t.label === '' ? 7 : 9}"/><text x="0" y="4.5">${esc(t.label)}</text></g>`);
  }
  o.push('</svg>');
  return o.join('');
}
