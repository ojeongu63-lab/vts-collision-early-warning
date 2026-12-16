/* 두 문서가 같이 쓰는 그림 · 상호작용. build.py 가 각 HTML 에 인라인합니다. 외부 라이브러리 없음. */
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const GNAME = ["평시", "Warning", "Alarm", "Emergency"];
  const GKEY = ["N", "W", "A", "E"];
  const GVAR = ["--g0", "--gW", "--gA", "--gE"];

  function el(tag, attrs, parent, text) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) {
      if (k === "style") e.setAttribute("style", attrs[k]);
      else e.setAttribute(k, attrs[k]);
    }
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function h(tag, cls, parent, html) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html != null) e.innerHTML = html;
    if (parent) parent.appendChild(e);
    return e;
  }
  const fmt = (v, d) => (v == null || isNaN(v) ? "–" : Number(v).toFixed(d == null ? 1 : d));
  const badge = (g) => `<span class="g ${GKEY[g]}">${GNAME[g]}</span>`;

  /* ---------- 툴팁 ---------- */
  let tip;
  function showTip(html, ev) {
    if (!tip) { tip = h("div", "", document.body); tip.id = "tip"; }
    tip.innerHTML = html;
    tip.style.display = "block";
    const pad = 14, w = tip.offsetWidth, hh = tip.offsetHeight;
    let x = ev.clientX + pad, y = ev.clientY + pad;
    if (x + w > window.innerWidth - 8) x = ev.clientX - w - pad;
    if (y + hh > window.innerHeight - 8) y = ev.clientY - hh - pad;
    tip.style.left = Math.max(8, x) + "px";
    tip.style.top = Math.max(8, y) + "px";
  }
  function hideTip() { if (tip) tip.style.display = "none"; }

  /* ---------- 목차 현재 위치 · 확대 보기 ---------- */
  function initPage() {
    const links = [...document.querySelectorAll("nav.toc a[href^='#']")];
    const map = new Map(links.map((a) => [a.getAttribute("href").slice(1), a]));
    if ("IntersectionObserver" in window && links.length) {
      const io = new IntersectionObserver((ents) => {
        ents.forEach((en) => {
          if (en.isIntersecting) {
            links.forEach((a) => a.classList.remove("on"));
            const a = map.get(en.target.id);
            if (a) a.classList.add("on");
          }
        });
      }, { rootMargin: "-20% 0px -70% 0px" });
      document.querySelectorAll("section[id], header[id]").forEach((s) => io.observe(s));
    }
    const lb = h("div", "lightbox", document.body);
    lb.setAttribute("role", "dialog");
    lb.addEventListener("click", () => lb.classList.remove("on"));
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") lb.classList.remove("on"); });
    document.querySelectorAll(".shot").forEach((s) => {
      s.setAttribute("tabindex", "0");
      s.setAttribute("title", "클릭하면 원본 크기로 봅니다");
      const open = () => { lb.innerHTML = ""; const im = h("img", "", lb); im.src = s.querySelector("img").src; im.alt = s.querySelector("img").alt; lb.classList.add("on"); };
      s.addEventListener("click", open);
      s.addEventListener("keydown", (e) => { if (e.key === "Enter") open(); });
    });
    document.querySelectorAll(".shot[data-pins]").forEach((s) => {
      JSON.parse(s.dataset.pins).forEach((p, i) => {
        const d = h("div", "pin", s, String(i + 1));
        d.style.left = p[0] + "%"; d.style.top = p[1] + "%";
      });
    });
  }

  /* ---------- 사례 하나 따라가기: 지도 + 등급 띠 + 거리 ---------- */
  function renderCase(root, D, opt) {
    opt = opt || {};
    const TMIN = opt.tmin ?? -16, TMAX = opt.tmax ?? 2.5;
    const nearest = (arr, t) => {
      let lo = 0, hi = arr.length - 1;
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (arr[m][0] < t) lo = m; else hi = m; }
      return Math.abs(arr[lo][0] - t) <= Math.abs(arr[hi][0] - t) ? arr[lo] : arr[hi];
    };
    const gradeAt = (runs, t) => { for (const r of runs) if (t >= r[0] && t < r[1]) return r[2]; return runs[runs.length - 1][2]; };
    const firstAlert = (runs, from) => { for (const r of runs) if (r[2] >= 1 && r[1] > from) return Math.max(r[0], from); return null; };
    const steadyAlert = (runs) => { for (const r of runs) if (r[2] >= 1 && r[1] - r[0] > 1) return r[0]; return null; };
    const tModel = steadyAlert(D.model), tCv = firstAlert(D.cv, TMIN), tLab = firstAlert(D.label, TMIN);
    /* 사례 데이터는 익명화돼 실제 시각이 없음 — 최근접 순간을 0 으로 한 상대 시각(분:초) */
    const clock = (t) => { const s = Math.round(Math.abs(t) * 60); const p = (n) => String(n).padStart(2, "0"); return `${s === 0 ? "" : t < 0 ? "−" : "+"}${p(Math.floor(s / 60))}:${p(s % 60)}`; };
    const rel = (t) => (Math.abs(t) < 0.05 ? "최근접 순간" : t < 0 ? `${fmt(-t)}분 전` : `${fmt(t)}분 후`);
    const nmToM = (v) => Math.round(v * 1852 / 10) * 10;
    const infoA = D.A_info, infoB = D.B_info;
    const nameA = opt.nameA || `${infoA.name} (약 ${infoA.loa_approx}m)`, nameB = opt.nameB || `${infoB.name} (약 ${infoB.loa_approx}m)`;
    const CVN = opt.cvName || "현행 방식", MN = opt.modelName || "AI 모델";

    root.innerHTML = "";
    const wrap = h("div", "case", root);
    const mapBox = h("div", "map", wrap);
    const side = h("div", "side", wrap);

    /* 지도 범위: 보여줄 시간대의 궤적 + 여유 */
    const vis = [...D.A, ...D.B].filter((p) => p[0] >= TMIN - 0.5 && p[0] <= TMAX + 0.5);
    let x0 = Math.min(...vis.map((p) => p[1])) - 650, x1 = Math.max(...vis.map((p) => p[1])) + 650;
    let y0 = Math.min(...vis.map((p) => p[2])) - 450, y1 = Math.max(...vis.map((p) => p[2])) + 350;
    const W = x1 - x0, H = y1 - y0;
    const X = (x) => x - x0, Y = (y) => y1 - y;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "두 선박의 궤적 지도", style: "width:100%;background:var(--card2);border-radius:10px" }, mapBox);
    const k = W / 330; // 대략 화면 1px 당 m (지도 폭 ~330px 기준) — 글자·기호 크기용
    el("clipPath", { id: "mclip" }, el("defs", {}, svg)).appendChild(el("rect", { x: 0, y: 0, width: W, height: H }));
    const g = el("g", { "clip-path": "url(#mclip)" }, svg);
    D.coast.forEach((l) => el("polyline", { points: l.map((p) => `${X(p[0])},${Y(p[1])}`).join(" "), style: "fill:none;stroke:var(--muted);stroke-width:1.3", "vector-effect": "non-scaling-stroke" }, g));
    el("text", { x: W - 12 * k, y: 20 * k, "text-anchor": "end", style: `font-size:${11 * k}px;fill:var(--muted)` }, g, "부산신항 · 해안선(국립해양조사원)");
    /* 북쪽 · 축척 */
    const sb = 500, sx = 14 * k, sy = H - 16 * k;
    el("line", { x1: sx, y1: sy, x2: sx + sb, y2: sy, style: "stroke:var(--sub);stroke-width:2", "vector-effect": "non-scaling-stroke" }, g);
    el("text", { x: sx, y: sy - 6 * k, style: `font-size:${10.5 * k}px;fill:var(--sub)` }, g, "500 m");
    el("text", { x: sx, y: 22 * k, style: `font-size:${12 * k}px;fill:var(--sub);font-weight:700` }, g, "N ↑");

    const shipCol = { A: "var(--shipA)", B: "var(--shipB)" };
    const full = {}, done = {}, mark = {}, proj = {}, lab = {};
    for (const s of ["A", "B"]) {
      full[s] = el("polyline", { points: D[s].map((p) => `${X(p[1])},${Y(p[2])}`).join(" "), style: `fill:none;stroke:${shipCol[s]};stroke-width:1.5;opacity:.28`, "vector-effect": "non-scaling-stroke" }, g);
      done[s] = el("polyline", { style: `fill:none;stroke:${shipCol[s]};stroke-width:2.6;stroke-linecap:round;stroke-linejoin:round`, "vector-effect": "non-scaling-stroke" }, g);
      proj[s] = el("line", { style: `stroke:${shipCol[s]};stroke-width:1.6;stroke-dasharray:5 4`, "vector-effect": "non-scaling-stroke" }, g);
    }
    /* 실제 최근접 위치 */
    const pa0 = nearest(D.A, 0), pb0 = nearest(D.B, 0);
    el("line", { x1: X(pa0[1]), y1: Y(pa0[2]), x2: X(pb0[1]), y2: Y(pb0[2]), style: "stroke:var(--gE);stroke-width:1.6;stroke-dasharray:1 4;stroke-linecap:round", "vector-effect": "non-scaling-stroke" }, g);
    [pa0, pb0].forEach((p) => el("circle", { cx: X(p[1]), cy: Y(p[2]), r: 26, style: "fill:none;stroke:var(--gE);stroke-width:1.6", "vector-effect": "non-scaling-stroke" }, g));
    const d0 = nearest(D.dist, 0)[1];
    const starLab = el("text", { x: Math.max(X(pa0[1]), X(pb0[1])) + 40, y: Y((pa0[2] + pb0[2]) / 2) - 6 * k, style: `font-size:${11 * k}px;fill:var(--ink);font-weight:700` }, g, "실제 최근접");
    el("tspan", { x: starLab.getAttribute("x"), dy: 13 * k, style: "font-weight:400;fill:var(--sub)" }, starLab, `${fmt(d0, 2)}해리 ≈ ${nmToM(d0)}m`);
    /* 예상 최근접(현행 방식) */
    const cpaLine = el("line", { style: "stroke:var(--cv);stroke-width:1.6;stroke-dasharray:2 3", "vector-effect": "non-scaling-stroke" }, g);
    const cpaDots = [el("circle", { r: 5 * k, style: "fill:var(--card);stroke:var(--cv);stroke-width:1.6", "vector-effect": "non-scaling-stroke" }, g), el("circle", { r: 5 * k, style: "fill:var(--card);stroke:var(--cv);stroke-width:1.6", "vector-effect": "non-scaling-stroke" }, g)];
    const cpaTxt = el("text", { style: `font-size:${11 * k}px;fill:var(--sub);paint-order:stroke;stroke:var(--card2);stroke-width:3px` }, g);
    /* 현재 두 배 사이 */
    const link = el("line", { style: "stroke:var(--ink);stroke-width:1;opacity:.55", "vector-effect": "non-scaling-stroke" }, g);
    for (const s of ["A", "B"]) {
      mark[s] = el("path", { d: `M0,${-11 * k} L${6.5 * k},${8 * k} L0,${4 * k} L${-6.5 * k},${8 * k} Z`, style: `fill:${shipCol[s]};stroke:var(--card);stroke-width:1.5`, "vector-effect": "non-scaling-stroke" }, g);
      lab[s] = el("text", { style: `font-size:${11.5 * k}px;fill:var(--ink);font-weight:700;paint-order:stroke;stroke:var(--card2);stroke-width:3px`, "vector-effect": "non-scaling-stroke" }, g, s === "A" ? nameA : nameB);
    }
    const mapCap = h("div", "legend", mapBox);
    mapCap.innerHTML = `<span><i class="sw line" style="background:var(--shipA)"></i>${nameA}</span><span><i class="sw line" style="background:var(--shipB)"></i>${nameB}</span>` +
      `<span><i class="sw dash" style="border-color:var(--sub)"></i>${CVN}의 직선 예측(15분)</span><span><i class="sw" style="border:1.6px solid var(--cv);border-radius:50%;background:none"></i>예측상 최근접 지점</span>`;

    /* 오른쪽: 수치 · 등급 띠 · 거리 */
    const ro = h("div", "readout c2", side);
    const RO = {};
    [["clock", "최근접 기준 시각"], ["rel", "최근접까지"], ["dist", "지금 두 배 거리"], ["dcpa", `${CVN} 예측 최근접`]].forEach(([k2, l]) => {
      const c = h("div", "", ro); h("div", "l", c, l); RO[k2] = h("div", "v", c); RO[k2 + "2"] = h("div", "v2", c);
    });
    const ro2 = h("div", "readout c3", side);
    [["lab", "실제 정답 (사후 확정)"], ["mod", `${MN} 판단`], ["cv", `${CVN} 판단`]].forEach(([k2, l]) => {
      const c = h("div", "", ro2); h("div", "l", c, l); RO[k2] = h("div", "v", c);
    });

    const TW = 540, L = 76, R = 10, TT = TW - L - R;
    const rowY = { lab: 22, mod: 68, cv: 100 }, RH = 22;
    const DY0 = 166, DH = 132;
    const TH = DY0 + DH + 34;
    const tx = (t) => L + ((t - TMIN) / (TMAX - TMIN)) * TT;
    const ts = el("svg", { viewBox: `0 0 ${TW} ${TH}`, role: "img", "aria-label": "시간에 따른 등급과 거리", style: "width:100%;touch-action:none;cursor:ew-resize" }, side);
    const rowName = { lab: "실제 정답", mod: MN, cv: CVN };
    const runsOf = { lab: D.label, mod: D.model, cv: D.cv };
    for (const key of ["lab", "mod", "cv"]) {
      el("text", { x: L - 8, y: rowY[key] + 15.5, "text-anchor": "end", style: "font-size:13px;fill:var(--ink);font-weight:650" }, ts, rowName[key]);
      el("rect", { x: L, y: rowY[key], width: TT, height: RH, rx: 3, style: "fill:var(--gNone)" }, ts);
      runsOf[key].forEach((r) => {
        const a = Math.max(r[0], TMIN), b = Math.min(r[1], TMAX);
        if (b <= a) return;
        const rc = el("rect", { x: tx(a), y: rowY[key], width: Math.max(0.8, tx(b) - tx(a)), height: RH, style: `fill:var(${GVAR[r[2]]})` }, ts);
        rc.addEventListener("mousemove", (ev) => showTip(`<b>${rowName[key]}</b> · ${badge(r[2])}<br>${rel(a)} → ${rel(b)}`, ev));
        rc.addEventListener("mouseleave", hideTip);
      });
    }
    /* 첫 경보 표시 */
    const flag = (t, key, text, below) => {
      if (t == null) return;
      const x = tx(t), y = below ? rowY[key] + RH + 2 : rowY[key] - 2;
      el("path", { d: below ? `M${x},${y} l-4.5,8 h9 z` : `M${x},${y} l-4.5,-8 h9 z`, style: "fill:var(--ink)" }, ts);
      el("text", { x: x + 8, y: below ? y + 14 : y - 4, style: "font-size:12.5px;fill:var(--ink);font-weight:700" }, ts, text);
    };
    flag(tModel, "mod", `${MN} 첫 경보 · ${fmt(-tModel)}분 전`, false);
    flag(tCv, "cv", `${CVN} 첫 경보 · ${fmt(-tCv)}분 전`, true);

    /* 거리 그래프 */
    const DMAX = 1.3;
    const dy = (v) => DY0 + DH - (Math.min(v, DMAX) / DMAX) * DH;
    [0, 0.5, 1.0].forEach((v) => {
      el("line", { x1: L, x2: L + TT, y1: dy(v), y2: dy(v), style: "stroke:var(--line);stroke-width:1" }, ts);
      el("text", { x: L - 8, y: dy(v) + 4, "text-anchor": "end", style: "font-size:12px;fill:var(--muted)" }, ts, v.toFixed(1));
    });
    el("text", { x: 2, y: DY0 - 8, style: "font-size:12.5px;fill:var(--sub);font-weight:650" }, ts, "거리 (해리)");
    el("line", { x1: L, x2: L + TT, y1: dy(0.3), y2: dy(0.3), style: "stroke:var(--gE);stroke-width:1;stroke-dasharray:4 3" }, ts);
    el("text", { x: L + TT - 2, y: dy(0.3) - 6, "text-anchor": "end", style: "font-size:12px;fill:var(--sub)" }, ts, "0.3해리 = 근접 기준");
    const pline = (arr) => arr.filter((p) => p[0] >= TMIN && p[0] <= TMAX).map((p) => `${tx(p[0]).toFixed(1)},${dy(p[1]).toFixed(1)}`).join(" ");
    el("polyline", { points: pline(D.dcpa), style: "fill:none;stroke:var(--cv);stroke-width:2;stroke-dasharray:6 4;stroke-linejoin:round" }, ts);
    el("polyline", { points: pline(D.dist), style: "fill:none;stroke:var(--ink);stroke-width:2;stroke-linejoin:round" }, ts);
    /* x 축 */
    const ticks = [-15, -10, -5, 0];
    ticks.filter((t) => t >= TMIN && t <= TMAX).forEach((t) => {
      el("line", { x1: tx(t), x2: tx(t), y1: DY0 + DH, y2: DY0 + DH + 4, style: "stroke:var(--line2)" }, ts);
      el("text", { x: tx(t), y: DY0 + DH + 18, "text-anchor": t === 2 ? "end" : "middle", style: `font-size:12.5px;fill:${t === 0 ? "var(--ink)" : "var(--muted)"};font-weight:${t === 0 ? 700 : 400}` }, ts, t === 0 ? "최근접" : t < 0 ? `${-t}분 전` : `${t}분 후`);
    });
    el("line", { x1: tx(0), x2: tx(0), y1: rowY.lab - 4, y2: DY0 + DH, style: "stroke:var(--line2);stroke-width:1" }, ts);
    const cur = el("line", { y1: 4, y2: DY0 + DH, style: "stroke:var(--accent);stroke-width:2" }, ts);
    const curDot = el("circle", { r: 4.5, style: "fill:var(--accent);stroke:var(--card);stroke-width:2" }, ts);
    const lg = h("div", "legend", side);
    lg.innerHTML = `<span><i class="sw" style="background:var(--g0)"></i>평시</span><span><i class="sw" style="background:var(--gW)"></i>Warning</span><span><i class="sw" style="background:var(--gA)"></i>Alarm</span><span><i class="sw" style="background:var(--gE)"></i>Emergency</span>` +
      `<span><i class="sw line" style="background:var(--ink)"></i>실제 거리</span><span><i class="sw dash" style="border-color:var(--cv)"></i>${CVN} 예측 최근접 거리</span>`;

    /* 조작부 */
    const ctl = h("div", "ctl", side);
    const play = h("button", "b", ctl, "▶ 재생");
    const rng = h("input", "", ctl);
    Object.assign(rng, { type: "range", min: TMIN, max: TMAX, step: 0.05 });
    rng.setAttribute("aria-label", "시각 이동");
    const presets = h("div", "ctl", side);
    [[-15, "15분 전"], [-10, "10분 전"], [-5, "5분 전"], [0, "최근접"]].forEach(([t, l]) => {
      const b = h("button", "b", presets, l); b.addEventListener("click", () => { stop(); set(t); });
    });

    function projAt(p) { // [t,x,y,sog,cog] → 15분 직선 투영 끝점 · 속도(m/min)
      const v = p[3] * 1852 / 60, c = (p[4] * Math.PI) / 180;
      return { vx: v * Math.sin(c), vy: v * Math.cos(c) };
    }
    function set(t) {
      t = Math.max(TMIN, Math.min(TMAX, t));
      rng.value = t;
      const pa = nearest(D.A, t), pb = nearest(D.B, t);
      for (const [s, p] of [["A", pa], ["B", pb]]) {
        done[s].setAttribute("points", D[s].filter((q) => q[0] <= t).map((q) => `${X(q[1])},${Y(q[2])}`).join(" "));
        mark[s].setAttribute("transform", `translate(${X(p[1])},${Y(p[2])}) rotate(${p[4]})`);
        const v = projAt(p);
        proj[s].setAttribute("x1", X(p[1])); proj[s].setAttribute("y1", Y(p[2]));
        proj[s].setAttribute("x2", X(p[1] + v.vx * 15)); proj[s].setAttribute("y2", Y(p[2] + v.vy * 15));
        const right = s === "A" ? pa[1] >= pb[1] : pb[1] > pa[1];
        lab[s].setAttribute("x", X(p[1]) + (right ? 14 * k : -14 * k));
        lab[s].setAttribute("text-anchor", right ? "start" : "end");
        lab[s].setAttribute("y", Y(p[2]) + 4 * k);
      }
      link.setAttribute("x1", X(pa[1])); link.setAttribute("y1", Y(pa[2])); link.setAttribute("x2", X(pb[1])); link.setAttribute("y2", Y(pb[2]));
      /* 현행 방식: 두 배가 지금 속도로 직진할 때 최근접 */
      const va = projAt(pa), vb = projAt(pb);
      const rx = pb[1] - pa[1], ry = pb[2] - pa[2], dvx = vb.vx - va.vx, dvy = vb.vy - va.vy;
      const dv2 = dvx * dvx + dvy * dvy;
      const tc = dv2 > 1e-6 ? -(rx * dvx + ry * dvy) / dv2 : 0;
      const tcpa = nearest(D.tcpa, t)[1], dcpa = nearest(D.dcpa, t)[1], dist = nearest(D.dist, t)[1];
      const show = tc > 0.2 && tc <= 15 && t < -0.3;
      [cpaLine, cpaTxt, ...cpaDots].forEach((e) => e.setAttribute("visibility", show ? "visible" : "hidden"));
      if (show) {
        const ax = pa[1] + va.vx * tc, ay = pa[2] + va.vy * tc, bx = pb[1] + vb.vx * tc, by = pb[2] + vb.vy * tc;
        cpaLine.setAttribute("x1", X(ax)); cpaLine.setAttribute("y1", Y(ay)); cpaLine.setAttribute("x2", X(bx)); cpaLine.setAttribute("y2", Y(by));
        cpaDots[0].setAttribute("cx", X(ax)); cpaDots[0].setAttribute("cy", Y(ay)); cpaDots[1].setAttribute("cx", X(bx)); cpaDots[1].setAttribute("cy", Y(by));
        const left = Math.min(X(ax), X(bx)) - 8 * k;
        cpaTxt.setAttribute("x", Math.max(left, 4 * k)); cpaTxt.setAttribute("y", (Y(ay) + Y(by)) / 2 + 4 * k);
        cpaTxt.setAttribute("text-anchor", left > 90 * k ? "end" : "start");
        cpaTxt.textContent = `예측 최근접 ${fmt(dcpa, 2)}해리`;
      }
      const gl = gradeAt(D.label, t), gm = gradeAt(D.model, t), gc = gradeAt(D.cv, t);
      RO.clock.textContent = clock(t);
      RO.clock2.textContent = opt.date || "";
      RO.rel.textContent = rel(t);
      RO.rel2.textContent = t < 0 ? "가장 가까워지는 순간까지" : "";
      RO.dist.textContent = `${fmt(dist, 2)}해리`;
      RO.dist2.textContent = `≈ ${nmToM(dist).toLocaleString()}m`;
      const pre = t < -0.3 && tcpa > 0;
      RO.dcpa.textContent = pre ? `${fmt(dcpa, 2)}해리` : "–";
      RO.dcpa2.textContent = pre ? (dcpa > 0.3 ? `${fmt(tcpa)}분 뒤 · 기준 밖 → 경보 없음` : `${fmt(tcpa)}분 뒤 · 기준 안`) : "최근접 지남";
      RO.lab.innerHTML = badge(gl); RO.mod.innerHTML = badge(gm); RO.cv.innerHTML = badge(gc);
      cur.setAttribute("x1", tx(t)); cur.setAttribute("x2", tx(t));
      curDot.setAttribute("cx", tx(t)); curDot.setAttribute("cy", dy(dist));
    }
    let timer = null;
    function stop() { if (timer) { clearInterval(timer); timer = null; play.textContent = "▶ 재생"; play.classList.remove("on"); } }
    play.addEventListener("click", () => {
      if (timer) return stop();
      let t = +rng.value; if (t >= TMAX - 0.1) t = TMIN;
      play.textContent = "❚❚ 멈춤"; play.classList.add("on");
      timer = setInterval(() => { t += 0.1; set(t); if (t >= TMAX) stop(); }, 60);
    });
    rng.addEventListener("input", () => { stop(); set(+rng.value); });
    const fromEv = (ev) => {
      const r = ts.getBoundingClientRect();
      const px = ((ev.clientX - r.left) / r.width) * TW;
      return TMIN + ((px - L) / TT) * (TMAX - TMIN);
    };
    let drag = false;
    ts.addEventListener("pointerdown", (ev) => { drag = true; ts.setPointerCapture(ev.pointerId); stop(); set(fromEv(ev)); });
    ts.addEventListener("pointermove", (ev) => { if (drag) set(fromEv(ev)); });
    ts.addEventListener("pointerup", () => (drag = false));
    if (opt.caption) { const c = document.getElementById(opt.caption); if (c) { c.style.marginTop = "14px"; side.appendChild(c); } }
    set(opt.start ?? -15);
    return { set };
  }

  /* ---------- 경보량 조절 곡선 (Warning 오경보/h ↔ 놓침) ---------- */
  function renderSweep(root, S, opt) {
    opt = opt || {};
    root.innerHTML = "";
    const XMAX = opt.xmax || 14, YMAX = opt.ymax || 45;
    const W = 640, Hh = 330, L = 66, R = 20, T = 16, B = 46;
    const PW = W - L - R, PH = Hh - T - B;
    const sx = (v) => L + (Math.min(v, XMAX) / XMAX) * PW, sy = (v) => T + PH - (v / YMAX) * PH;
    const svg = el("svg", { viewBox: `0 0 ${W} ${Hh}`, role: "img", "aria-label": "Warning 오경보와 놓침의 관계" }, root);
    for (let v = 0; v <= YMAX; v += 10) {
      el("line", { x1: L, x2: L + PW, y1: sy(v), y2: sy(v), style: "stroke:var(--line)" }, svg);
      el("text", { x: L - 8, y: sy(v) + 4, "text-anchor": "end", style: "font-size:11.5px;fill:var(--muted)" }, svg, v + "%");
    }
    for (let v = 0; v <= XMAX; v += 2) {
      el("line", { x1: sx(v), x2: sx(v), y1: T + PH, y2: T + PH + 4, style: "stroke:var(--line2)" }, svg);
      el("text", { x: sx(v), y: T + PH + 18, "text-anchor": "middle", style: "font-size:11.5px;fill:var(--muted)" }, svg, v);
    }
    el("line", { x1: L, x2: L + PW, y1: T + PH, y2: T + PH, style: "stroke:var(--line2)" }, svg);
    el("text", { x: L + PW / 2, y: Hh - 6, "text-anchor": "middle", style: "font-size:12.5px;fill:var(--sub)" }, svg, "Warning 오경보 (시간당 건수) →  많을수록 화면이 번잡");
    el("text", { x: 14, y: T + PH / 2, "text-anchor": "middle", transform: `rotate(-90 14 ${T + PH / 2})`, style: "font-size:12.5px;fill:var(--sub)" }, svg, `${opt.missWord || "놓침"} (낮을수록 좋음)`);
    const series = opt.series || [{ name: "AI 모델 (TCN)", pts: S.tcn, col: "var(--accent)" }];
    const inR = (p) => p[0] <= XMAX + 0.01;
    series.forEach((s) => {
      const pts = s.pts.filter(inR);
      el("polyline", { points: pts.map((p) => `${sx(p[0])},${sy(p[1])}`).join(" "), style: `fill:none;stroke:${s.col};stroke-width:2.2;stroke-linejoin:round;stroke-linecap:round` }, svg);
      let lp = pts[0], dy = 4, dx = 8, anchor = "start";
      if (s.label) {
        lp = pts.reduce((a, b) => (Math.abs(b[0] - s.label.x) < Math.abs(a[0] - s.label.x) ? b : a));
        dy = s.label.dy; dx = s.label.dx || 0; anchor = s.label.anchor || "middle";
      }
      el("text", { x: sx(lp[0]) + dx, y: sy(lp[1]) + dy, "text-anchor": anchor, style: "font-size:12.5px;fill:var(--ink);font-weight:650;paint-order:stroke;stroke:var(--card);stroke-width:4px" }, svg, s.name);
    });
    /* 현행 방식 점 */
    const cv = S.cv;
    el("circle", { cx: sx(cv[0]), cy: sy(cv[1]), r: 6, style: "fill:var(--cv);stroke:var(--card);stroke-width:2" }, svg);
    el("text", { x: sx(cv[0]) + 10, y: sy(cv[1]) + 4, style: "font-size:12px;fill:var(--ink);font-weight:600" }, svg, `${opt.cvLabel || "현행 방식"} (${fmt(cv[0])}건/h · ${opt.missWord || "놓침"} ${fmt(cv[1])}%)`);
    /* 현재 운용점 */
    const op = S.op;
    el("circle", { cx: sx(op[0]), cy: sy(op[1]), r: 9, style: "fill:none;stroke:var(--ink);stroke-width:1.5" }, svg);
    const below = opt.opLabelPos === "below-left";
    el("text", { x: sx(op[0]) + (below ? -12 : 12), y: sy(op[1]) + (below ? 22 : -8), "text-anchor": below ? "end" : "start", style: "font-size:12px;fill:var(--ink);font-weight:700;paint-order:stroke;stroke:var(--card);stroke-width:4px" }, svg, opt.opLabel || "현재 설정");
    (opt.extraOps || []).forEach((o) => {
      el("circle", { cx: sx(o.p[0]), cy: sy(o.p[1]), r: 8, style: "fill:none;stroke:var(--ink);stroke-width:1.2;stroke-dasharray:2 2" }, svg);
      el("text", { x: sx(o.p[0]) + 12, y: sy(o.p[1]) - 12, style: "font-size:12px;fill:var(--sub);paint-order:stroke;stroke:var(--card);stroke-width:4px" }, svg, o.label);
    });
    const sel = el("g", {}, svg);
    const selLine = el("line", { style: "stroke:var(--accent);stroke-width:1;stroke-dasharray:3 3" }, sel);
    const selLineY = el("line", { style: "stroke:var(--accent);stroke-width:1;stroke-dasharray:3 3" }, sel);
    const selDot = el("circle", { r: 6, style: "fill:var(--accent);stroke:var(--card);stroke-width:2" }, sel);

    /* 호버 — 가장 가까운 점 */
    const all = [];
    series.forEach((s) => s.pts.filter(inR).forEach((p) => all.push({ s, p })));
    all.push({ s: { name: opt.cvLabel || "현행 방식 (등속 외삽)" }, p: cv });
    const hit = el("rect", { x: L, y: T, width: PW, height: PH, style: "fill:transparent" }, svg);
    hit.addEventListener("mousemove", (ev) => {
      const r = svg.getBoundingClientRect();
      const mx = ((ev.clientX - r.left) / r.width) * W, my = ((ev.clientY - r.top) / r.height) * Hh;
      let best = null, bd = 1e9;
      all.forEach((o) => { const d = Math.hypot(sx(o.p[0]) - mx, sy(o.p[1]) - my); if (d < bd) { bd = d; best = o; } });
      if (best && bd < 40) showTip(`<b>${best.s.name}</b><br>Warning 오경보 ${fmt(best.p[0])}건/h (약 ${Math.round(60 / best.p[0])}분에 1번)<br>${opt.missWord || "놓침"} ${fmt(best.p[1])}%` + (best.p[2] != null ? `<br><span style="color:var(--muted)">W 기준선 ${best.p[2]}</span>` : ""), ev);
      else hideTip();
    });
    hit.addEventListener("mouseleave", hideTip);

    if (!opt.slider) { sel.setAttribute("visibility", "hidden"); return; }
    const pts = S.tcn.filter((p) => p[0] >= 2.5 && p[0] <= 12.6).sort((a, b) => a[0] - b[0]);
    const ctl = h("div", "ctl", root);
    h("span", "small sub", ctl, "허용할 Warning 오경보");
    const rg = h("input", "", ctl);
    Object.assign(rg, { type: "range", min: 0, max: pts.length - 1, step: 1 });
    rg.setAttribute("aria-label", "Warning 오경보 허용치");
    const ro = h("div", "readout c4", root);
    const R0 = {};
    [["fa", "Warning 오경보"], ["every", "잘못 켜지는 노란불"], ["miss", "놓침"], ["w", "Warning 기준선"]].forEach(([k2, l]) => { const c = h("div", "", ro); h("div", "l", c, l); R0[k2] = h("div", "v", c); });
    const set = (i) => {
      const p = pts[i];
      rg.value = i;
      selDot.setAttribute("cx", sx(p[0])); selDot.setAttribute("cy", sy(p[1]));
      selLine.setAttribute("x1", sx(p[0])); selLine.setAttribute("x2", sx(p[0])); selLine.setAttribute("y1", sy(p[1])); selLine.setAttribute("y2", T + PH);
      selLineY.setAttribute("x1", L); selLineY.setAttribute("x2", sx(p[0])); selLineY.setAttribute("y1", sy(p[1])); selLineY.setAttribute("y2", sy(p[1]));
      R0.fa.textContent = `시간당 ${fmt(p[0])}건`;
      R0.every.textContent = `약 ${Math.round(60 / p[0])}분에 1번`;
      R0.miss.textContent = `${fmt(p[1])}%`;
      R0.w.textContent = String(p[2]) + (p[3] ? " (현재)" : "");
    };
    rg.addEventListener("input", () => set(+rg.value));
    set(pts.findIndex((p) => p[3]));
  }

  /* ---------- 두 막대 비교 (모델 vs 현행 방식) — 지표마다 제 눈금 ---------- */
  function renderCompare(root, rows, opt) {
    opt = opt || {};
    root.innerHTML = "";
    const names = opt.names || ["AI 모델", "현행 방식"];
    const cols = opt.cols || ["var(--accent)", "var(--cv)"];
    const lg = h("div", "legend", root);
    lg.innerHTML = names.map((n, i) => `<span><i class="sw" style="background:${cols[i]}"></i>${n}</span>`).join("");
    rows.forEach((r) => {
      const box = h("div", "cmprow", root);
      h("div", "", box, `<div style="font-weight:650;font-size:14.5px;line-height:1.4">${r.label}</div><div class="small muted" style="line-height:1.4">${r.hint || ""}</div>`);
      const bars = h("div", "", box);
      bars.style.position = "relative";
      const max = r.max || Math.max(...r.vals) * 1.15;
      r.vals.forEach((v, i) => {
        const line = h("div", "", bars);
        line.style.cssText = "display:flex;align-items:center;gap:8px;height:24px";
        const track = h("div", "", line);
        track.style.cssText = "flex:1;position:relative;height:16px";
        const b = h("div", "", track);
        b.style.cssText = `position:absolute;left:0;top:0;bottom:0;width:${(v / max) * 100}%;background:${cols[i]};border-radius:0 4px 4px 0`;
        const val = h("div", "tnum", line, `${r.fmt ? r.fmt(v) : v}${r.unit || ""}`);
        val.style.cssText = `width:${opt.valw || 86}px;font-size:14px;font-weight:${i === 0 ? 700 : 500};color:${i === 0 ? "var(--ink)" : "var(--sub)"}`;
        line.addEventListener("mousemove", (ev) => showTip(`<b>${names[i]}</b> · ${r.label}<br>${r.fmt ? r.fmt(v) : v}${r.unit || ""}${r.tip ? "<br>" + r.tip : ""}`, ev));
        line.addEventListener("mouseleave", hideTip);
      });
      if (r.ref != null) {
        box.style.paddingTop = "30px";
        const ref = h("div", "", bars);
        const w = opt.valw || 86;
        const at = `calc((100% - ${w + 8}px) * ${r.ref / max})`;
        ref.style.cssText = `position:absolute;top:-6px;bottom:-4px;left:${at};border-left:2px dashed var(--gE)`;
        const rt = h("div", "small", bars, r.refLabel);
        const flip = r.ref / max > 0.55;
        rt.style.cssText = `position:absolute;top:-24px;left:${at};transform:translateX(${flip ? "calc(-100% - 5px)" : "5px"});color:var(--sub);white-space:nowrap;font-size:12.5px`;
      }
    });
  }

  /* ---------- 가로 묶음 막대 (여러 범주 × 여러 계열) ---------- */
  function renderGroups(root, groups, opt) {
    root.innerHTML = "";
    if (!opt.noLegend) {
      const lg = h("div", "legend", root);
      lg.innerHTML = opt.series.map((s) => `<span><i class="sw" style="background:${s.col}"></i>${s.name}</span>`).join("");
    }
    const max = opt.max;
    groups.forEach((gp) => {
      const box = h("div", "cmprow", root);
      h("div", "", box, `<div style="font-weight:650;font-size:14.5px;line-height:1.4">${gp.label}</div><div class="small muted" style="line-height:1.4">${gp.hint || ""}</div>`);
      const bars = h("div", "", box);
      gp.vals.forEach((v, i) => {
        const s = opt.series[i];
        const line = h("div", "", bars);
        line.style.cssText = "display:flex;align-items:center;gap:8px;height:24px";
        const track = h("div", "", line);
        track.style.cssText = "flex:1;position:relative;height:16px";
        const b = h("div", "", track);
        const col = typeof s.col === "function" ? s.col(gp) : s.col;
        b.style.cssText = `position:absolute;left:0;top:0;bottom:0;width:${(v / max) * 100}%;background:${gp.col || col};border-radius:0 4px 4px 0`;
        const val = h("div", "tnum", line, `${fmt(v, opt.dec)}${opt.unit || ""}`);
        val.style.cssText = `width:${opt.valw || 70}px;font-size:14px;font-weight:${i === opt.bold ? 700 : 500};color:${i === opt.bold ? "var(--ink)" : "var(--sub)"}`;
        line.addEventListener("mousemove", (ev) => showTip(`<b>${gp.label}</b> · ${s.name}<br>${fmt(v, opt.dec)}${opt.unit || ""}`, ev));
        line.addEventListener("mouseleave", hideTip);
      });
    });
  }

  /* ---------- 100칸 (평시 94 : 위험 6) ---------- */
  function renderWaffle(root, parts) {
    root.innerHTML = "";
    const g = h("div", "", root);
    g.style.cssText = "display:grid;grid-template-columns:repeat(20,1fr);gap:3px;max-width:420px";
    parts.forEach((p) => {
      for (let i = 0; i < p.n; i++) {
        const c = h("div", "", g);
        c.style.cssText = `aspect-ratio:1;border-radius:2px;background:${p.col}`;
        c.addEventListener("mousemove", (ev) => showTip(`<b>${p.name}</b> · 100칸 중 ${p.n}칸`, ev));
        c.addEventListener("mouseleave", hideTip);
      }
    });
    const lg = h("div", "legend", root);
    lg.innerHTML = parts.map((p) => `<span><i class="sw" style="background:${p.col}"></i>${p.name} ${p.n}</span>`).join("");
  }

  window.VTS = { initPage, renderCase, renderSweep, renderCompare, renderGroups, renderWaffle, showTip, hideTip };
})();
