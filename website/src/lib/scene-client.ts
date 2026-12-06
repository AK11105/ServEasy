/*
 * Scene engine. Every diagram on the site is a scene: static SVG rendered at build time
 * (see render.ts) plus a list of steps. Here each step's actions are compiled into ONE
 * GSAP timeline. That timeline is then driven by either
 *   - scroll (mode "pin": the figure is pinned and scroll scrubs the timeline), or
 *   - time   (mode "play": runs once when it enters the screen),
 * and by the play/pause, previous/next and step-dot controls.
 * Discrete things (token labels, which node is highlighted) are derived from the timeline's
 * current time, so scrubbing backwards always shows the correct state.
 */
import { gsap } from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { ScrollToPlugin } from 'gsap/ScrollToPlugin';

gsap.registerPlugin(ScrollTrigger, ScrollToPlugin);

const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const tokW = (l: string) => l === '' ? 14 : Math.max(38, Math.round(l.length * 7 + 20));
const KINDS = ['k-info', 'k-ok', 'k-bad', 'k-warn'];

type Act = { do: string; t?: number; [k: string]: any };

function init(fig: HTMLElement) {
  const data = JSON.parse(fig.querySelector('.scene-data')!.textContent!);
  const svg = fig.querySelector('svg') as SVGSVGElement;
  const q = (s: string) => svg.querySelector(s) as SVGGraphicsElement | null;
  const nodes: Record<string, any> = Object.fromEntries(data.nodes.map((n: any) => [n.id, n]));
  const centre = (id: string): [number, number] => [nodes[id].x + nodes[id].w / 2, nodes[id].y - 13];
  const tokEl = (id: string) => q(`.tok[data-id="${id}"]`)!;
  const nodeEl = (id: string) => q(`.n[data-id="${id}"]`);
  const anyEl = (id: string) => q(`[data-id="${id}"]`);
  const ride = (id: string) => q(`[data-ride="${id}"]`) as unknown as SVGPathElement;
  const trace = (id: string) => q(`[data-trace="${id}"]`) as unknown as SVGPathElement;
  fig.classList.add('js');

  // initial state
  svg.querySelectorAll<SVGGraphicsElement>('.tok').forEach((t) => gsap.set(t, { x: +t.dataset.x!, y: +t.dataset.y! }));
  svg.querySelectorAll<SVGPathElement>('.et').forEach((p) => {
    const L = p.getTotalLength();
    (p as any)._L = L;
    p.style.strokeDasharray = String(L);
    p.style.strokeDashoffset = String(L);
  });

  // ---- discrete, time-derived state
  const labelEv: Record<string, { t: number; label: string; kind: string }[]> = {};
  const cur: Record<string, { label: string; kind: string }> = {};
  for (const t of data.tokens) { labelEv[t.id] = [{ t: -1, label: t.label, kind: t.kind }]; cur[t.id] = { label: t.label, kind: t.kind }; }
  const focusEv: { t: number; nodes: string[] }[] = [];

  // ---- compile the steps into a timeline
  const tl = gsap.timeline({ paused: true, defaults: { ease: 'power2.inOut' } });
  const stepTimes: number[] = [];
  let cursor = 0.25;

  const addAct = (a: Act, t0: number): number => {
    const e = { immediateRender: false } as any;
    switch (a.do) {
      case 'go': {
        const el = tokEl(a.tok), path = ride(a.edge), L = path.getTotalLength();
        const dur = a.dur ?? 0.9, rev = !!a.rev, o = { p: rev ? 1 : 0 };
        tl.fromTo(o, { p: rev ? 1 : 0 }, {
          p: rev ? 0 : 1, duration: dur, ease: a.ease ?? 'power1.inOut', immediateRender: false,
          onUpdate() { const pt = path.getPointAtLength(o.p * L); gsap.set(el, { x: pt.x, y: pt.y }); },
        }, t0);
        const tr = trace(a.edge);
        if (tr && !rev && !a.notrace) tl.fromTo(tr, { strokeDashoffset: (tr as any)._L }, { strokeDashoffset: 0, duration: dur, ease: a.ease ?? 'power1.inOut', ...e }, t0);
        return dur;
      }
      case 'xy': {
        tl.to(tokEl(a.tok), { x: a.x, y: a.y, duration: a.dur ?? 0.8, ease: a.ease ?? 'power2.inOut', ...e }, t0);
        return a.dur ?? 0.8;
      }
      case 'put': {
        const [cx, cy] = a.node ? centre(a.node) : [0, 0];
        tl.set(tokEl(a.tok), { x: a.x ?? cx + (a.dx ?? 0), y: a.y ?? cy + (a.dy ?? 0), ...e }, t0);
        return 0;
      }
      case 'spawn': {
        const el = tokEl(a.tok);
        if (a.node) { const [cx, cy] = centre(a.node); tl.set(el, { x: cx + (a.dx ?? 0), y: cy + (a.dy ?? 0), ...e }, t0); }
        tl.fromTo(el, { opacity: 0, scale: 0.5 }, { opacity: 1, scale: 1, duration: 0.35, ease: 'back.out(2.2)', ...e }, t0);
        return 0.35;
      }
      case 'drop':
        tl.to(tokEl(a.tok), { opacity: 0, scale: 0.6, duration: 0.3, ...e }, t0);
        return 0.3;
      case 'reject': {
        const el = tokEl(a.tok);
        labelEv[a.tok].push({ t: t0, label: a.label ?? cur[a.tok].label, kind: 'bad' });
        cur[a.tok] = { label: a.label ?? cur[a.tok].label, kind: 'bad' };
        tl.to(el, { x: '+=7', duration: 0.07, repeat: 5, yoyo: true, ease: 'sine.inOut', ...e }, t0);
        tl.to(el, { y: '+=58', opacity: 0, scale: 0.7, duration: 0.55, ease: 'power2.in', ...e }, t0 + 0.5);
        return 1.05;
      }
      case 'badge': {
        const el = anyEl(a.id)!;
        tl.fromTo(el, { opacity: 0, scale: 0.4 }, { opacity: 1, scale: 1, duration: 0.35, ease: 'back.out(3)', ...e }, t0);
        if (a.fade) tl.to(el, { opacity: 0, duration: 0.4, ...e }, t0 + a.fade);
        return 0.35;
      }
      case 'pulse': {
        const el = nodeEl(a.node)!;
        tl.fromTo(el, { scale: 1 }, { scale: 1.06, duration: 0.2, yoyo: true, repeat: 1, ...e }, t0);
        return 0.4;
      }
      case 'label': {
        labelEv[a.tok].push({ t: t0, label: a.text, kind: a.kind ?? cur[a.tok].kind });
        cur[a.tok] = { label: a.text, kind: a.kind ?? cur[a.tok].kind };
        tl.fromTo(tokEl(a.tok), { scale: 1 }, { scale: 1.14, duration: 0.14, yoyo: true, repeat: 1, ...e }, t0);
        return 0.3;
      }
      case 'show': {
        const ids: string[] = Array.isArray(a.ids) ? a.ids : [a.ids];
        ids.forEach((id, i) => { const el = anyEl(id); if (el) tl.fromTo(el, { opacity: 0 }, { opacity: a.to ?? 1, duration: a.dur ?? 0.4, ...e }, t0 + i * (a.stagger ?? 0)); });
        return (a.dur ?? 0.4) + ids.length * (a.stagger ?? 0);
      }
      case 'hide': {
        const ids: string[] = Array.isArray(a.ids) ? a.ids : [a.ids];
        ids.forEach((id) => { const el = anyEl(id); if (el) tl.to(el, { opacity: 0, duration: a.dur ?? 0.3, ...e }, t0); });
        return a.dur ?? 0.3;
      }
      case 'grow': {
        const el = anyEl(a.id)!;
        tl.fromTo(el, { scaleX: 0, opacity: 1 }, { scaleX: 1, duration: a.dur ?? 1, ease: 'none', transformOrigin: '0% 50%', ...e }, t0);
        return a.dur ?? 1;
      }
      case 'draw': {
        const tr = trace(a.edge);
        if (tr) tl.fromTo(tr, { strokeDashoffset: (tr as any)._L }, { strokeDashoffset: 0, duration: a.dur ?? 0.7, ...e }, t0);
        return a.dur ?? 0.7;
      }
      case 'pop': { // scale-in for several things with a stagger
        const ids: string[] = a.ids;
        ids.forEach((id, i) => { const el = anyEl(id); if (el) tl.fromTo(el, { opacity: 0, scale: 0.6 }, { opacity: 1, scale: 1, duration: 0.4, ease: 'back.out(2)', ...e }, t0 + i * (a.stagger ?? 0.08)); });
        return 0.4 + ids.length * (a.stagger ?? 0.08);
      }
    }
    throw new Error('unknown act ' + a.do);
  };

  data.steps.forEach((s: any, i: number) => {
    tl.addLabel('s' + i, cursor);
    stepTimes.push(cursor);
    const at = Array.isArray(s.at) ? s.at : s.at ? [s.at] : [];
    focusEv.push({ t: cursor, nodes: at });
    let end = 0;
    for (const a of s.acts) end = Math.max(end, (a.t ?? 0) + addAct(a, cursor + (a.t ?? 0)));
    cursor += Math.max(end, 0.7) + (s.hold ?? 0.55);
  });
  tl.to({}, { duration: 0.01 }, cursor);
  const total = tl.duration();
  const endOf = (i: number) => (i + 1 < stepTimes.length ? stepTimes[i + 1] - 0.02 : total);

  // ---- state derived from time
  const lastApplied: Record<string, any> = {};
  const applyState = (t: number) => {
    for (const id in labelEv) {
      let ev = labelEv[id][0];
      for (const x of labelEv[id]) if (x.t <= t + 1e-6) ev = x;
      if (lastApplied[id] === ev) continue;
      lastApplied[id] = ev;
      const el = tokEl(id), w = tokW(ev.label);
      el.querySelector('text')!.textContent = ev.label;
      const r = el.querySelector('rect')!; r.setAttribute('width', String(w)); r.setAttribute('x', String(-w / 2));
      el.classList.remove(...KINDS); el.classList.add('k-' + ev.kind);
    }
    let fi = -1;
    focusEv.forEach((f, i) => { if (f.t <= t + 1e-6) fi = i; });
    const on = new Set(fi >= 0 ? focusEv[fi].nodes : []);
    const done = new Set<string>();
    for (let i = 0; i < fi; i++) focusEv[i].nodes.forEach((n) => done.add(n));
    for (const id in nodes) {
      const el = nodeEl(id); if (!el) continue;
      el.classList.toggle('on', on.has(id));
      el.classList.toggle('done', !on.has(id) && done.has(id));
    }
    fig.classList.toggle('has-focus', on.size > 0);
  };

  // ---- caption + dots
  const cap = fig.querySelector('.cap') as HTMLElement | null;
  const dotsEl = fig.querySelector('.cap-dots');
  const dots: HTMLButtonElement[] = [];
  let stepIdx = -1;
  if (dotsEl) {
    data.steps.forEach((s: any, i: number) => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'dot'; b.setAttribute('aria-label', `Step ${i + 1}: ${s.title.replace(/<[^>]+>/g, '')}`);
      b.addEventListener('click', () => goTo(i));
      dotsEl.appendChild(b); dots.push(b);
    });
  }
  // narrow screens: the diagram scrolls sideways, keep the active part in view
  const stage = fig.querySelector('.stage') as HTMLElement;
  const panTo = (nodeId?: string) => {
    if (!nodeId || !nodes[nodeId] || stage.scrollWidth <= stage.clientWidth + 4) return;
    const k = svg.getBoundingClientRect().width / svg.viewBox.baseVal.width, n = nodes[nodeId];
    gsap.to(stage, { scrollLeft: Math.max(0, (n.x + n.w / 2) * k - stage.clientWidth / 2), duration: 0.5, overwrite: true });
  };
  const setStep = (i: number) => {
    if (i === stepIdx || !cap) { return; }
    stepIdx = i;
    const s = data.steps[i];
    panTo(Array.isArray(s.at) ? s.at[0] : s.at);
    cap.querySelector('.cap-n')!.textContent = `Step ${i + 1} of ${data.steps.length}`;
    cap.querySelector('.cap-title')!.innerHTML = s.title;
    cap.querySelector('.cap-text')!.innerHTML = s.text;
    dots.forEach((d, k) => { d.classList.toggle('on', k === i); d.classList.toggle('past', k < i); });
    if (!reduce) gsap.fromTo([cap.querySelector('.cap-title'), cap.querySelector('.cap-text')], { opacity: 0.2, y: 5 }, { opacity: 1, y: 0, duration: 0.32, ease: 'power2.out', overwrite: true });
  };
  const update = () => {
    const t = tl.time();
    applyState(t);
    let i = 0;
    stepTimes.forEach((st, k) => { if (st <= t + 1e-3) i = k; });
    setStep(i);
  };
  tl.eventCallback('onUpdate', update);
  update();

  if (data.loop) { tl.repeat(-1).repeatDelay(1.4); }

  // ---- drivers
  let st: ScrollTrigger | null = null;
  let auto: gsap.core.Tween | null = null;
  const playBtn = fig.querySelector('[data-act="play"]') as HTMLButtonElement | null;
  const setPlaying = (on: boolean) => {
    fig.classList.toggle('playing', on);
    if (playBtn) { playBtn.setAttribute('aria-label', on ? 'Pause' : 'Play'); (playBtn.querySelector('.lbl') as HTMLElement).textContent = on ? 'Pause' : (tl.progress() >= 0.995 ? 'Replay' : 'Play'); }
  };
  let seek: gsap.core.Tween | null = null;
  const killAuto = () => { if (auto) { auto.kill(); auto = null; } if (seek) { seek.kill(); seek = null; } setPlaying(false); };

  const pinned = data.mode === 'pin' && !reduce && !data.bare;
  if (pinned) {
    st = ScrollTrigger.create({
      trigger: fig, start: 'top top+=78', end: () => '+=' + Math.round(total * data.scroll),
      pin: true, pinSpacing: true, scrub: 0.7, animation: tl, anticipatePin: 1, invalidateOnRefresh: true,
    });
    const stop = () => { if (auto) killAuto(); };
    window.addEventListener('wheel', stop, { passive: true });
    window.addEventListener('touchstart', stop, { passive: true });
    window.addEventListener('keydown', stop);
  } else if (!data.bare) {
    // timed playback, started when it scrolls into view
    ScrollTrigger.create({ trigger: fig, start: 'top 78%', once: true, onEnter: () => { if (!reduce) { tl.play(0); setPlaying(true); } } });
    tl.eventCallback('onComplete', () => setPlaying(false));
  } else if (!reduce) {
    ScrollTrigger.create({ trigger: fig, start: 'top 95%', once: true, onEnter: () => tl.play(0) });
  }

  const scrollPosFor = (time: number) => st!.start + (time / total) * (st!.end - st!.start);
  const goTo = (i: number) => {
    i = Math.max(0, Math.min(data.steps.length - 1, i));
    killAuto();
    const target = endOf(i);
    if (reduce) { tl.pause(); tl.time(target); return; }
    if (pinned && st) gsap.to(window, { scrollTo: { y: scrollPosFor(target), autoKill: false }, duration: 0.7, ease: 'power2.inOut' });
    else { tl.pause(); seek = gsap.to(tl, { time: target, duration: 0.7, ease: 'power2.inOut' }); }
  };

  const togglePlay = () => {
    if (fig.classList.contains('playing')) { if (pinned) killAuto(); else { tl.pause(); setPlaying(false); } return; }
    if (pinned && st) {
      const y = window.scrollY;
      const from = Math.max(y, st.start);
      const restart = st.progress >= 0.995;
      const startY = restart ? st.start : from;
      const lead = restart || y < st.start ? 0.5 : 0;
      const remain = ((st.end - startY) / (st.end - st.start)) * total;
      killAuto();
      setPlaying(true);
      auto = gsap.to(window, { scrollTo: { y: st.end, autoKill: false }, duration: remain + lead, ease: 'none', onComplete: () => { auto = null; setPlaying(false); }, onInterrupt: () => setPlaying(false) });
      if (restart || y < st.start) { window.scrollTo({ top: startY }); }
    } else {
      if (tl.progress() >= 0.995) tl.restart(); else tl.play();
      setPlaying(true);
    }
  };
  fig.querySelector('[data-act="prev"]')?.addEventListener('click', () => goTo(stepIdx - 1));
  fig.querySelector('[data-act="next"]')?.addEventListener('click', () => goTo(stepIdx + 1));
  playBtn?.addEventListener('click', togglePlay);
  // clicking a node jumps to the first step that focuses it
  svg.querySelectorAll<SVGGElement>('.n').forEach((n) => {
    const id = n.dataset.id!;
    const i = focusEv.findIndex((f) => f.nodes.includes(id));
    if (i >= 0 && !data.bare) { n.style.cursor = 'pointer'; n.addEventListener('click', () => goTo(i)); }
  });
}

const start = () => {
  document.querySelectorAll<HTMLElement>('figure.scene').forEach(init);
  window.addEventListener('load', () => ScrollTrigger.refresh());
};
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start); else start();
