/* ServEasy docs: small vanilla JS, no dependencies. */
(function () {
  "use strict";
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var NS = "http://www.w3.org/2000/svg";

  /* ---------- theme ---------- */
  var root = document.documentElement;
  $("#theme").addEventListener("click", function () {
    var cur = root.getAttribute("data-theme") ||
      (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    var next = cur === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    try { localStorage.setItem("se-theme", next); } catch (e) {}
  });

  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }

  /* ---------- code blocks: wrap + copy ---------- */
  $$("pre").forEach(function (pre) {
    if (pre.parentNode.classList.contains("code")) return;
    var wrap = document.createElement("div"); wrap.className = "code";
    pre.parentNode.insertBefore(wrap, pre); wrap.appendChild(pre);
    var b = document.createElement("button"); b.className = "copy"; b.type = "button"; b.textContent = "Copy";
    b.addEventListener("click", function () {
      var text = pre.innerText.replace(/\n$/, "");
      var done = function () { b.textContent = "Copied"; b.classList.add("done"); setTimeout(function () { b.textContent = "Copy"; b.classList.remove("done"); }, 1400); };
      if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(done);
      else { var ta = document.createElement("textarea"); ta.value = text; document.body.appendChild(ta); ta.select(); try { document.execCommand("copy"); done(); } catch (e) {} ta.remove(); }
    });
    wrap.appendChild(b);
  });

  /* ---------- tabs ---------- */
  $$(".tabs").forEach(function (t, n) {
    var panels = $$(".tabpanel", t);
    var list = document.createElement("div"); list.className = "tablist"; list.setAttribute("role", "tablist");
    panels.forEach(function (p, i) {
      var b = document.createElement("button"); b.type = "button"; b.setAttribute("role", "tab");
      b.textContent = p.getAttribute("data-tab"); b.id = "tab" + n + "-" + i;
      p.setAttribute("role", "tabpanel"); p.setAttribute("aria-labelledby", b.id);
      b.addEventListener("click", function () { select(i); });
      b.addEventListener("keydown", function (e) {
        if (e.key === "ArrowRight") select((i + 1) % panels.length, true);
        if (e.key === "ArrowLeft") select((i - 1 + panels.length) % panels.length, true);
      });
      list.appendChild(b);
    });
    t.insertBefore(list, t.firstChild);
    function select(i, focus) {
      $$("button", list).forEach(function (b, j) { b.setAttribute("aria-selected", j === i ? "true" : "false"); b.tabIndex = j === i ? 0 : -1; if (focus && j === i) b.focus(); });
      panels.forEach(function (p, j) { p.hidden = j !== i; });
    }
    select(0);
  });

  /* ---------- TOC scrollspy ---------- */
  var links = $$(".toc a");
  if (links.length && "IntersectionObserver" in window) {
    var map = {}; links.forEach(function (a) { map[a.getAttribute("href").slice(1)] = a; });
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting && map[e.target.id]) { links.forEach(function (l) { l.classList.remove("on"); }); map[e.target.id].classList.add("on"); } });
    }, { rootMargin: "-80px 0px -70% 0px" });
    $$(".doc h2[id], .doc h3[id]").forEach(function (h) { io.observe(h); });
  }

  /* ---------- search ---------- */
  var modal = $("#search"), q = $("#search-q"), res = $("#search-r"), data = null, sel = 0, shown = [];
  function loadData(cb) {
    if (data) return cb();
    var s = document.createElement("script"); s.src = (document.body.getAttribute("data-base") || "") + "/assets/search-data.js";
    s.onload = function () { data = window.SE_SEARCH || []; cb(); };
    s.onerror = function () { data = []; cb(); };
    document.head.appendChild(s);
  }
  function openSearch() { modal.hidden = false; q.value = ""; q.focus(); loadData(function () { render(""); }); }
  function closeSearch() { modal.hidden = true; }
  function render(term) {
    term = term.trim().toLowerCase();
    var words = term.split(/\s+/).filter(Boolean);
    var scored = [];
    (data || []).forEach(function (d) {
      if (!words.length) { if (d.a === "" ) scored.push([1, d]); return; }
      var h = (d.h + " " + d.t).toLowerCase(), x = d.x.toLowerCase(), s = 0, ok = true;
      words.forEach(function (w) {
        var inH = h.indexOf(w) >= 0, inX = x.indexOf(w) >= 0;
        if (!inH && !inX) ok = false;
        if (inH) s += 6; if (inX) s += 1;
        if (h.split(/\W+/).indexOf(w) >= 0) s += 3;
      });
      if (ok) scored.push([s, d]);
    });
    scored.sort(function (a, b) { return b[0] - a[0]; });
    shown = scored.slice(0, 12).map(function (s) { return s[1]; });
    sel = 0;
    res.innerHTML = shown.length ? shown.map(function (d, i) {
      var snip = d.x;
      if (words.length) { var k = snip.toLowerCase().indexOf(words[0]); if (k > 40) snip = "…" + snip.slice(k - 30); }
      return '<li role="option" aria-selected="' + (i === 0) + '"><a href="' + d.p + d.a + '"><small>' + esc(d.t) + "</small><b>" + esc(d.h) + "</b><span>" + esc(snip) + "</span></a></li>";
    }).join("") : '<li class="empty">Nothing found. Try a shorter word, a flag name, or a status code.</li>';
  }
  function move(d) {
    var items = $$("li[role=option]", res); if (!items.length) return;
    items[sel].setAttribute("aria-selected", "false");
    sel = (sel + d + items.length) % items.length;
    items[sel].setAttribute("aria-selected", "true"); items[sel].scrollIntoView({ block: "nearest" });
  }
  $("#search-open").addEventListener("click", openSearch);
  q.addEventListener("input", function () { render(q.value); });
  q.addEventListener("keydown", function (e) {
    if (e.key === "ArrowDown") { e.preventDefault(); move(1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); move(-1); }
    else if (e.key === "Enter" && shown[sel]) { location.href = shown[sel].p + shown[sel].a; }
  });
  modal.addEventListener("mousedown", function (e) { if (e.target === modal) closeSearch(); });
  document.addEventListener("keydown", function (e) {
    var typing = /^(INPUT|TEXTAREA|SELECT)$/.test((document.activeElement || {}).tagName || "");
    if (e.key === "Escape" && !modal.hidden) closeSearch();
    else if ((e.key === "/" && !typing) || ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k")) { e.preventDefault(); openSearch(); }
  });

  /* ---------- sha256 (sync) for the A/B simulator, same hash the server uses ---------- */
  function sha256hex(str) {
    var utf8 = unescape(encodeURIComponent(str)), bytes = [], k;
    for (k = 0; k < utf8.length; k++) bytes.push(utf8.charCodeAt(k));
    var K = [], p = 2, n = 0; function frac(x) { return ((x - Math.floor(x)) * 4294967296) | 0; }
    while (n < 64) { var pr = true; for (var d = 2; d * d <= p; d++) if (p % d === 0) { pr = false; break; } if (pr) { K[n++] = frac(Math.cbrt(p)); } p++; }
    var H = []; p = 2; n = 0; while (n < 8) { var pr2 = true; for (var d2 = 2; d2 * d2 <= p; d2++) if (p % d2 === 0) { pr2 = false; break; } if (pr2) { H[n++] = frac(Math.sqrt(p)); } p++; }
    var l = bytes.length * 8; bytes.push(0x80); while (bytes.length % 64 !== 56) bytes.push(0);
    for (k = 7; k >= 0; k--) bytes.push(k > 3 ? 0 : (l >>> (k * 8)) & 255);
    for (var o = 0; o < bytes.length; o += 64) {
      var w = [], t;
      for (t = 0; t < 16; t++) w[t] = (bytes[o + 4 * t] << 24) | (bytes[o + 4 * t + 1] << 16) | (bytes[o + 4 * t + 2] << 8) | bytes[o + 4 * t + 3];
      for (t = 16; t < 64; t++) { var a0 = w[t - 15], a1 = w[t - 2]; var s0 = ((a0 >>> 7) | (a0 << 25)) ^ ((a0 >>> 18) | (a0 << 14)) ^ (a0 >>> 3); var s1 = ((a1 >>> 17) | (a1 << 15)) ^ ((a1 >>> 19) | (a1 << 13)) ^ (a1 >>> 10); w[t] = (w[t - 16] + s0 + w[t - 7] + s1) | 0; }
      var v = H.slice(); for (t = 0; t < 64; t++) {
        var S1 = ((v[4] >>> 6) | (v[4] << 26)) ^ ((v[4] >>> 11) | (v[4] << 21)) ^ ((v[4] >>> 25) | (v[4] << 7));
        var ch = (v[4] & v[5]) ^ (~v[4] & v[6]); var t1 = (v[7] + S1 + ch + K[t] + w[t]) | 0;
        var S0 = ((v[0] >>> 2) | (v[0] << 30)) ^ ((v[0] >>> 13) | (v[0] << 19)) ^ ((v[0] >>> 22) | (v[0] << 10));
        var mj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]); var t2 = (S0 + mj) | 0;
        v = [(t1 + t2) | 0, v[0], v[1], v[2], (v[3] + t1) | 0, v[4], v[5], v[6]];
      }
      for (t = 0; t < 8; t++) H[t] = (H[t] + v[t]) | 0;
    }
    return H.map(function (x) { return ("00000000" + (x >>> 0).toString(16)).slice(-8); }).join("");
  }
  window.__sha256 = sha256hex;

  /* ---------- routing simulator ---------- */
  var sim = $("#routing-sim");
  if (sim) {
    var strat = "canary", pct = 10, wA = 70, version = "v1";
    var els = { pct: $("#sim-pct", sim), wA: $("#sim-wa", sim), pctv: $("#sim-pct-v", sim), wav: $("#sim-wa-v", sim), res: $(".result", sim), ba: $(".bin.a .dots", sim), bb: $(".bin.b .dots", sim), ca: $(".bin.a .n", sim), cb: $(".bin.b .n", sim), out: $(".out", sim) };
    function ui() {
      $$("[data-strat]", sim).forEach(function (b) { b.setAttribute("aria-pressed", b.getAttribute("data-strat") === strat); });
      $$(".only", sim).forEach(function (r) { r.classList.toggle("hidden", r.getAttribute("data-only").split(" ").indexOf(strat) < 0); });
      var cfg;
      if (strat === "static") cfg = '"my_model": {"strategy": "static", "version": "' + version + '"}';
      else if (strat === "canary") cfg = '"my_model": {"strategy": "canary", "primary": "v1", "canary": "v2", "canary_percent": ' + pct + '}';
      else cfg = '"my_model": {"strategy": "ab", "variants": {"v1": ' + wA + ', "v2": ' + (100 - wA) + '}}';
      els.out.textContent = cfg; els.pctv.textContent = pct; els.wav.textContent = wA + " / " + (100 - wA);
    }
    $$("[data-strat]", sim).forEach(function (b) { b.addEventListener("click", function () { strat = b.getAttribute("data-strat"); ui(); }); });
    els.pct.addEventListener("input", function () { pct = +els.pct.value; ui(); });
    els.wA.addEventListener("input", function () { wA = +els.wA.value; ui(); });
    $("#sim-ver", sim).addEventListener("change", function (e) { version = e.target.value; ui(); });
    $("#sim-send", sim).addEventListener("click", function () {
      var N = 200, a = 0, b = 0, i;
      els.ba.innerHTML = ""; els.bb.innerHTML = "";
      for (i = 0; i < N; i++) {
        var toB;
        if (strat === "static") toB = version === "v2";
        else if (strat === "canary") toB = (1 + Math.floor(Math.random() * 100)) < pct;   // same test as routing_service.py
        else { var id = "req-" + Math.random().toString(36).slice(2) + i; var bucket = Number(BigInt("0x" + sha256hex(id)) % 100n); toB = !(bucket < wA); }
        var d = document.createElement("i"); d.className = "dot"; d.style.animationDelay = (reduced ? 0 : i * 4) + "ms";
        if (toB) { b++; els.bb.appendChild(d); } else { a++; els.ba.appendChild(d); }
      }
      els.ca.textContent = a; els.cb.textContent = b;
      var msg = "<b>" + (b / N * 100).toFixed(1) + "%</b> went to v2 and <b>" + (a / N * 100).toFixed(1) + "%</b> to v1 over " + N + " requests.";
      if (strat === "canary") msg += " The server's test is <code>randint(1,100) &lt; canary_percent</code>, so the long-run canary share is <b>" + Math.max(0, pct - 1) + "%</b>, one point under the number you set.";
      if (strat === "ab") msg += " Each request got a random ID here. In production the split follows <code>X-Request-ID</code>: the same ID always lands on the same version.";
      els.res.innerHTML = msg;
    });
    ui();
  }

  /* ---------- pickle gate explainer ---------- */
  var gate = $("#gate");
  if (gate) {
    var gf = $("#gate-file", gate), gm = $("#gate-mode", gate), ga = $("#gate-allow", gate), gy = $("#gate-yes", gate), gd = $("#gate-danger", gate), gs = $("#gate-size", gate), go_ = $("#gate-out", gate);
    function gateRun() {
      var f = gf.value, allow = ga.checked || gy.checked, tty = gm.value === "tty", big = gs.checked, cls = "ok", t;
      var why = gy.checked ? "<code>--yes</code> implies <code>--allow-load</code>" : "you passed <code>--allow-load</code>";
      if (f === "bin45") f = "mine";
      if (f === "bin") f = "mine";
      if (f === "known") {
        if (big) { cls = "ok"; t = "<b>Not deserialized.</b> Pickle files over 100 MB are never loaded during inspection. The static scan still reads the file and the facts come from it."; }
        else { cls = "ok"; t = "<b>Loaded without asking.</b> A static scan found that the file imports only well-known ML library classes, so <code>deploy</code> loads it to read the details, in a separate process. No flag needed."; }
      } else if (f === "mine") {
        if (big) { cls = "ok"; t = "<b>Not deserialized.</b> Over 100 MB is never loaded for inspection. The scan result is used instead and the deployment is marked not validated."; }
        else if (allow) { cls = "warn"; t = "<b>Deserialized</b>, because " + why + ". The file imports code that is not a known ML library, so loading it runs that code. Only do this for files you trust."; }
        else if (tty) { cls = "warn"; t = "<b>You are asked first</b> (default: no). The file imports code that is not a known ML library. If you say no, <code>deploy</code> uses the static scan and the template, and marks the deployment <em>not validated</em>."; }
        else { cls = "ok"; t = "<b>Not deserialized.</b> Without a terminal and without <code>--allow-load</code> the file is not loaded. <code>deploy</code> uses the static scan and marks the deployment not validated. This also applies to a file with an unrecognised extension, which is scanned like any pickle."; }
      } else if (f === "evil") {
        if (allow && gd.checked) { cls = "bad"; t = "<b>Deserialized</b>, because you passed <code>--allow-dangerous</code> with " + why + ". The file imports system calls. It will run them."; }
        else { cls = "ok"; t = "<b>Refused.</b> The file imports system calls (<code>os</code>, <code>subprocess</code>, <code>eval</code>, file writes). <code>--allow-load</code> and <code>--yes</code> do not override this; only <code>--allow-dangerous</code> together with <code>--allow-load</code> does. <code>deploy</code> exits with an error."; }
      } else if (f === "pt") { cls = "ok"; t = "<b>Scanned first.</b> A state dict is read with <code>weights_only=True</code>. A TorchScript archive is recognised without being run. A full pickled model is reported, not loaded."; }
      else if (f === "onnx") { cls = "ok"; t = "<b>Parsed, not unpickled.</b> The ONNX file is read as a protobuf graph."; }
      else if (f === "st") { cls = "ok"; t = "<b>Header only.</b> Tensor names, shapes and metadata are read; no tensors are loaded."; }
      else { cls = "ok"; t = "<b>JSON reads only.</b> <code>config.json</code>, <code>modules.json</code> and similar files are read; no weights are loaded."; }
      go_.className = "gate-out " + cls;
      go_.innerHTML = t + "<br><small>Validation runs in a separate process, and only if the file was allowed to load.</small>";
    }
    $$("select,input", gate).forEach(function (x) { x.addEventListener("input", gateRun); x.addEventListener("change", gateRun); });
    gateRun();
  }

  /* ---------- API_KEYS builder ---------- */
  var kb = $("#keybuilder");
  if (kb) {
    var rows = $("#kb-rows", kb), outk = $("#kb-out", kb);
    function kbUpdate() {
      var parts = $$(".kb-row", rows).map(function (r) {
        var k = $(".k", r).value.trim(), t = $(".t", r).value.trim(), s = $$("input[type=checkbox]:checked", r).map(function (c) { return c.value; }).join(",");
        return k && t && s ? k + ":" + t + ":" + s : null;
      }).filter(Boolean);
      outk.textContent = parts.length ? "API_KEYS=" + parts.join(";") : "API_KEYS=   (fill in a key, a tenant and at least one scope)";
    }
    function addRow(k, t, scopes) {
      var d = document.createElement("div"); d.className = "field kb-row";
      d.innerHTML = '<input class="k" type="text" placeholder="key" aria-label="API key" value="' + k + '"><input class="t" type="text" placeholder="tenant" aria-label="Tenant" value="' + t + '">' +
        ["predict", "read_models", "admin"].map(function (s) { return '<label style="min-width:0;font-weight:500"><input type="checkbox" value="' + s + '"' + (scopes.indexOf(s) >= 0 ? " checked" : "") + "> " + s + "</label>"; }).join("") +
        '<button type="button" class="tool" aria-label="Remove key">✕</button>';
      d.addEventListener("input", kbUpdate); d.addEventListener("change", kbUpdate);
      $("button", d).addEventListener("click", function () { d.remove(); kbUpdate(); });
      rows.appendChild(d); kbUpdate();
    }
    $("#kb-add", kb).addEventListener("click", function () { addRow("", "", []); });
    addRow("replace-me-with-a-long-random-string", "tenant_a", ["predict", "read_models"]);
  }

  /* ---------- help filter ---------- */
  var hf = $("#help-filter");
  if (hf) {
    var items = $$("[data-q]");
    var cnt = $("#help-count");
    hf.addEventListener("input", function () {
      var w = hf.value.toLowerCase().split(/\s+/).filter(Boolean), n = 0;
      items.forEach(function (it) {
        var txt = (it.getAttribute("data-q") + " " + it.textContent).toLowerCase();
        var ok = w.every(function (x) { return txt.indexOf(x) >= 0; });
        it.classList.toggle("hidden", !ok); if (ok) n++;
        if (it.tagName === "DETAILS" && w.length && ok) it.open = true;
      });
      cnt.textContent = w.length ? n + " match" + (n === 1 ? "" : "es") : "";
    });
  }
})();
