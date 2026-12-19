"""Look of the app: digit colours, palettes, Gradio theme, CSS and browser-side JavaScript."""
import gradio as gr


DIGIT_COLORS = [
    "#F43F8E", "#FB7A3C", "#E9A100", "#45B36B", "#14B8A6",
    "#0EA5E9", "#6366F1", "#8B5CF6", "#D946EF", "#64748B",
]

PALETTES = [
    ("bubblegum", "#FF5C9E"),
    ("tangerine", "#F97316"),
    ("sunshine", "#FACC15"),
    ("leaf", "#22C55E"),
    ("mint", "#14B8A6"),
    ("sky", "#0EA5E9"),
    ("ocean", "#3B82F6"),
    ("indigo", "#6366F1"),
    ("grape", "#7C3AED"),
    ("slate", "#64748B"),
]


FONT = [gr.themes.GoogleFont("Nunito", weights=(400, 600, 700, 800)), "ui-rounded", "system-ui", "sans-serif"]
THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.pink,
    secondary_hue=gr.themes.colors.violet,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_lg,
    font=FONT,
    font_mono=FONT,
)

PALETTE_CSS = "".join(f'html[data-palette="{n}"]{{--accent:{c};}}\n' for n, c in PALETTES)

CSS = """
:root{
  --accent:#FF5C9E;
  --ink:#2B2540; --muted:#6F678A; --card:#ffffff; --card2:#FBF7FC;
  --teal-ink:#0B7F74; --violet-ink:#5B47D6; --warn-ink:#98570F;
  --peach:#FF9A5A;
  --accent-ink:color-mix(in srgb,var(--accent) 72%,#000);
  --accent-hover:color-mix(in srgb,var(--accent) 86%,#000);
  --bg:color-mix(in srgb,var(--accent) 6%,#fff);
  --accent-soft:color-mix(in srgb,var(--accent) 14%,var(--card));
  --line:color-mix(in srgb,var(--accent) 16%,var(--card));
  --track:color-mix(in srgb,var(--accent) 10%,var(--card));
  --shadow:color-mix(in srgb,var(--accent) 16%,transparent);
}
html[data-mode="dark"]{
  --ink:#F4EFFA; --muted:#A8A0C0; --card:#1D1A29; --card2:#262234;
  --teal-ink:#5EEAD4; --violet-ink:#C4B8FF; --warn-ink:#FFC999;
  --accent-ink:color-mix(in srgb,var(--accent) 55%,#fff);
  --bg:color-mix(in srgb,var(--accent) 9%,#0E0C15);
  --shadow:rgba(0,0,0,.35);
}
__PALETTES__

body,gradio-app{background:var(--bg)!important;}
.gradio-container{
  --body-background-fill:var(--bg); --body-text-color:var(--ink); --body-text-color-subdued:var(--muted);
  --background-fill-primary:var(--card); --background-fill-secondary:var(--card2);
  --block-background-fill:transparent; --block-border-width:0px; --block-shadow:none;
  --block-label-background-fill:var(--accent-soft); --block-label-text-color:var(--accent-ink);
  --block-title-text-color:var(--ink); --block-info-text-color:var(--muted);
  --border-color-primary:var(--line); --color-accent:var(--accent); --input-background-fill:var(--card);
  --button-primary-background-fill:var(--accent); --button-primary-background-fill-hover:var(--accent-hover);
  --button-primary-text-color:#fff; --button-primary-border-color:transparent;
  --button-primary-shadow:0 10px 22px var(--shadow);
  --button-secondary-background-fill:var(--card); --button-secondary-background-fill-hover:var(--accent-soft);
  --button-secondary-border-color:var(--line); --button-secondary-text-color:var(--ink);
  --checkbox-background-color:var(--card); --checkbox-border-color:var(--line);
  --checkbox-label-background-fill:var(--card); --checkbox-label-background-fill-hover:var(--accent-soft);
  --checkbox-label-background-fill-selected:var(--accent-soft);
  --checkbox-label-border-color:var(--line); --checkbox-label-border-color-selected:var(--accent);
  --checkbox-label-text-color:var(--ink); --checkbox-label-text-color-selected:var(--accent-ink);
  --checkbox-background-color-selected:var(--accent); --checkbox-border-color-selected:var(--accent);
  width:100%!important;max-width:920px!important;margin:0 auto!important;background:transparent!important;color:var(--ink);
}
footer{display:none!important;}

.top{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:14px 24px;padding:8px 4px 16px;}
.brand h1{margin:0;font-size:32px;font-weight:800;letter-spacing:-.02em;line-height:1.05;color:var(--ink)!important;}
.brand p{margin:4px 0 0;font-size:14px;color:var(--muted);}
.controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap;}
.swatches{display:flex;flex-wrap:wrap;max-width:100%;gap:6px;padding:6px; border-radius:14px;background:var(--card);border:1px solid var(--line);}
.sw{width:34px;height:34px;padding:0;border-radius:10px;border:0;background:var(--s);color:#fff;cursor:pointer;
  display:inline-flex;align-items:center;justify-content:center;font:800 16px 'Nunito',ui-rounded,system-ui,sans-serif;
  box-shadow:inset 0 -3px 0 rgba(0,0,0,.13);transition:transform .12s,box-shadow .12s;}
.sw:hover{transform:translateY(-1px);box-shadow:inset 0 -3px 0 rgba(0,0,0,.13),0 5px 12px color-mix(in srgb,var(--s) 28%,transparent);}
.sw[aria-pressed="true"]{box-shadow:inset 0 0 0 2px rgba(255,255,255,.8),inset 0 -3px 0 rgba(0,0,0,.13),0 0 0 2px var(--s);}
.ctl{display:inline-flex;align-items:center;gap:8px;height:38px;padding:0 15px;border-radius:999px;cursor:pointer;
  border:1px solid var(--line);background:var(--card);color:var(--ink);font:inherit;font-size:14px;font-weight:700;}
.ctl:hover{background:var(--accent-soft);}
.ctl svg{width:16px;height:16px;flex:none;}
.when-light,.when-dark{display:inline-flex;align-items:center;gap:8px;}
html[data-mode="dark"] .when-light,html:not([data-mode="dark"]) .when-dark{display:none!important;}
.sw:focus-visible,.ctl:focus-visible,.modal-x:focus-visible{outline:2px solid var(--accent);outline-offset:3px;}

.nn-card{background:var(--card)!important;border:1px solid var(--line)!important;border-radius:28px!important;padding:22px!important;
  box-shadow:0 14px 34px var(--shadow);}
.stage-head h2{margin:0 0 4px;font-size:22px;font-weight:800;color:var(--ink)!important;}
.stage-head p{margin:0 0 4px;font-size:14px;color:var(--muted);}
.stage-canvas{border-radius:22px!important;overflow:hidden;border:2px dashed color-mix(in srgb,var(--accent) 50%,transparent)!important;}
.live{display:flex;align-items:center;gap:16px;padding:14px 18px;border-radius:20px;background:var(--accent-soft);}
.live.idle{background:var(--card2);}
.live-title{font-size:20px;font-weight:800;color:var(--ink);}
.live-sub{font-size:14px;color:var(--muted);}

.tile{display:inline-flex;align-items:center;justify-content:center;flex:none;color:#fff;font-weight:800;
  background:var(--c);box-shadow:inset 0 -4px 0 rgba(0,0,0,.14);}
.tile.sm{width:34px;height:34px;border-radius:11px;font-size:18px;}
.tile.lg{width:64px;height:64px;border-radius:20px;font-size:38px;box-shadow:inset 0 -5px 0 rgba(0,0,0,.14);}
.tile.xl{width:96px;height:96px;border-radius:30px;font-size:58px;box-shadow:inset 0 -7px 0 rgba(0,0,0,.14);}
.tile.ghost{background:var(--line);color:var(--muted);box-shadow:none;}

.label{font-size:14px;font-weight:700;color:var(--ink);}
.sub{font-size:13px;line-height:1.4;color:var(--muted);max-width:180px;}
.sub.wide{max-width:none;margin-bottom:10px;}

.verdicts{display:flex;flex-wrap:wrap;gap:18px 30px;align-items:flex-start;margin-bottom:24px;}
.verdict{display:flex;flex-direction:column;gap:8px;}
.verdict.grow{flex:1;min-width:170px;}
.chips{display:flex;flex-wrap:wrap;gap:8px;}
.chip{display:inline-flex;gap:6px;align-items:center;padding:5px 12px;border-radius:999px;font-size:13px;font-weight:700;
  color:var(--c);background:color-mix(in srgb,var(--c) 14%,var(--card));}
.chip b{font-size:15px;}
.tip{margin:0 0 18px;padding:10px 14px;border-radius:12px;background:color-mix(in srgb,var(--peach) 16%,var(--card));
  color:var(--warn-ink);font-size:14px;font-weight:600;}

.bars{display:grid;gap:7px;margin-top:10px;}
.bar-row{display:grid;grid-template-columns:18px 1fr 44px;align-items:center;gap:12px;}
.bar-label{font-weight:800;color:var(--muted);}
.bar-row.top .bar-label{color:var(--ink);}
.bar-track{display:block;height:10px;border-radius:999px;background:var(--track);overflow:hidden;}
.bar-track i{display:block;height:100%;border-radius:999px;}
.bar-track i.sup{background:var(--accent);} .bar-track i.uns{background:#14B8A6;} .bar-track i.ens{background:#8B7CF6;}
.bar-val{font-size:13px;font-weight:700;color:var(--muted);text-align:right;font-variant-numeric:tabular-nums;}
.bar-val.strong{color:var(--ink);}

.votes{display:grid;gap:8px;}
.vrow{display:grid;grid-template-columns:minmax(150px,1.3fr) 34px 1fr 44px;align-items:center;gap:14px;
  padding:10px 14px;border-radius:14px;background:var(--card2);border-left:4px solid transparent;}
.vrow.dissent{background:color-mix(in srgb,var(--peach) 14%,var(--card));border-left-color:var(--peach);}
.lrow{display:grid;grid-template-columns:minmax(190px,1.4fr) 1.4fr 64px;align-items:center;gap:14px;
  padding:10px 14px;border-radius:14px;background:var(--card2);}
.vname{display:flex;flex-direction:column;align-items:flex-start;gap:4px;font-weight:700;color:var(--ink);}
.model-name{display:flex;align-items:center;gap:7px;}
.model-name b{font-weight:800;}
.algo-info{width:20px;height:20px;padding:0;border-radius:50%;border:0;background:var(--accent);color:#fff;
  display:inline-flex;align-items:center;justify-content:center;font:800 13px Georgia,serif;cursor:pointer;
  box-shadow:0 3px 8px var(--shadow);transition:transform .12s;}
.algo-info:hover{transform:scale(1.12);}
.algo-info:focus-visible{outline:2px solid var(--accent-ink);outline-offset:2px;}
.pill{padding:2px 9px;border-radius:999px;font-size:12px;font-weight:700;}
.pill.sup{background:color-mix(in srgb,var(--accent) 16%,var(--card));color:var(--accent-ink);}
.pill.uns{background:color-mix(in srgb,#14B8A6 16%,var(--card));color:var(--teal-ink);}
.pill.ens{background:color-mix(in srgb,#8B7CF6 16%,var(--card));color:var(--violet-ink);}

.shots{display:flex;flex-wrap:wrap;gap:16px;margin:12px 0 22px;}
.shot{margin:0;width:128px;}
.shot img{display:block;width:112px;height:112px;border-radius:18px;border:1px solid var(--line);background:#fff;}
.shot figcaption{margin-top:8px;display:flex;flex-direction:column;gap:2px;font-size:12px;color:var(--muted);}
.shot figcaption b{font-size:13px;color:var(--ink);}
.map{display:block;width:100%;height:auto;}

.empty{padding:44px 20px;text-align:center;border:2px dashed var(--line);border-radius:20px;}
.empty-title{font-size:18px;font-weight:800;margin-bottom:6px;color:var(--ink);}
.empty-text{font-size:14px;color:var(--muted);}
.note{margin-top:16px;padding:14px 16px;border-radius:14px;background:color-mix(in srgb,#14B8A6 11%,var(--card));
  color:var(--teal-ink);font-size:14px;line-height:1.55;}

button[role="tab"]{font-weight:700!important;}
button[role="tab"][aria-selected="true"]{color:var(--accent-ink)!important;}

.modal{position:fixed;inset:0;z-index:10000;display:none;align-items:center;justify-content:center;padding:20px;
  background:rgba(16,10,28,.55);backdrop-filter:blur(4px);font-family:'Nunito',ui-rounded,system-ui,sans-serif;}
.modal.open{display:flex;}
.modal-card{position:relative;width:min(620px,100%);max-height:88vh;overflow:auto;padding:28px;border-radius:28px;
  background:var(--card);color:var(--ink);border:1px solid var(--line);box-shadow:0 30px 80px rgba(0,0,0,.35);
  font-size:15px;line-height:1.55;}
.modal-card h2{margin:14px 0 8px;font-size:26px;font-weight:800;letter-spacing:-.01em;color:var(--ink);}
.modal-card h3{margin:20px 0 6px;font-size:16px;font-weight:800;color:var(--accent-ink);}
.modal-card p{margin:0 0 8px;color:var(--ink);}
.modal-card ol{margin:0;padding-left:22px;}
.modal-card li{margin:4px 0;}
.modal-card .fine{margin-top:18px;font-size:13px;color:var(--muted);}
.modal-card .marks{display:flex;gap:5px;flex-wrap:wrap;padding-right:44px;}
.modal-x{position:absolute;top:16px;right:16px;width:36px;height:36px;display:inline-flex;align-items:center;justify-content:center;
  border-radius:50%;border:1px solid var(--line);background:var(--card2);color:var(--ink);cursor:pointer;padding:0;}
.modal-x:hover{background:var(--accent-soft);}
.modal-x svg{width:16px;height:16px;}

.trained{font-size:12px;font-weight:600;color:var(--muted);}
.study{color:var(--ink);font-size:14px;line-height:1.55;}
.study h3{margin:24px 0 10px;font-size:16px;font-weight:800;color:var(--accent-ink)!important;}
.study p{margin:8px 0;color:var(--ink);}
.study .note{margin:12px 0;}
.study thead,.study tbody,.study tr{border:0!important;}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(110px,1fr));gap:10px;margin:12px 0;}
.stat{padding:12px 14px;border-radius:16px;background:var(--card2);display:flex;flex-direction:column;}
.stat b{font-size:24px;font-weight:800;line-height:1.2;color:var(--ink);}
.stat span{font-size:12px;color:var(--muted);}
.tscroll{overflow-x:auto;margin:6px 0 10px;}
.study table{width:100%;border:0!important;border-collapse:collapse;margin:0;font-size:13px;font-variant-numeric:tabular-nums;}
.study th,.study td{padding:7px 9px;border:0!important;border-bottom:1px solid var(--line)!important;
  text-align:right;color:var(--ink);background:transparent;vertical-align:top;}
.study th{font-weight:800;color:var(--muted);}
.study th:first-child,.study td:first-child{text-align:left;}
.study table.wide-first td:first-child{font-weight:700;min-width:120px;}
.study table.wide-first th:nth-child(2):last-child,.study table.wide-first td:nth-child(2):last-child{text-align:left;}
.study tr.pick td{background:var(--accent-soft);font-weight:800;}
.bar-row.count{grid-template-columns:18px 1fr 56px;}
.bar-row.count .bar-track i{background:var(--accent);}
.shot.small{width:84px;}
.shot.small img{width:84px;height:84px;}
.chart{display:block;width:100%;height:auto;margin-bottom:8px;}
.chart text{font-size:12px;fill:var(--muted);}
.chart line.grid{stroke:var(--line);stroke-width:1;}
.chart polyline{fill:none;stroke-width:2.5;}
.chart polyline.val{stroke:var(--accent);}
.chart polyline.train{stroke:var(--violet-ink);stroke-dasharray:7 5;}
.chart circle.val{fill:var(--accent);stroke:var(--card);stroke-width:2;}
.chart circle.train{fill:var(--violet-ink);stroke:var(--card);stroke-width:2;}
.chart circle.best{fill:none;stroke:var(--ink);stroke-width:2;}
.legend{display:flex;flex-wrap:wrap;gap:16px;font-size:12px;font-weight:700;color:var(--muted);margin-bottom:6px;}
.legend span{display:inline-flex;align-items:center;gap:6px;}
.legend i{display:inline-block;width:18px;height:0;border-top:3px solid var(--accent);}
.legend i.train{border-top:3px dashed var(--violet-ink);}
.legend i.best{width:12px;height:12px;border:2px solid var(--ink);border-radius:50%;}
.cms{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:18px;}
.cm{margin:0;min-width:0;}
.cm figcaption{font-weight:800;margin-bottom:4px;color:var(--ink);}
.study .cm table{table-layout:fixed;min-width:330px;font-size:11px;}
.study .cm th,.study .cm td,.study .cm th:first-child{padding:5px 0;text-align:center;border:1px solid var(--card)!important;}
.study .cm td.cell{background:color-mix(in srgb,var(--accent-ink) var(--p),var(--card));}
.study .cm td.cell.strong{color:var(--card);font-weight:800;}
@media (max-width:480px){.cms{grid-template-columns:minmax(0,1fr);}}
""".replace("__PALETTES__", PALETTE_CSS)

JS = """
() => {
  const root = document.documentElement;
  const algorithmInfo = __ALGORITHM_INFO__;
  const store = {
    get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch (e) {} },
  };
  const setMode = (m) => {
    root.dataset.mode = m;
    document.body.classList.toggle('dark', m === 'dark');
    store.set('dl-mode', m);
  };
  const setPalette = (p) => {
    root.dataset.palette = p;
    document.querySelectorAll('.sw[data-palette]').forEach((b) =>
      b.setAttribute('aria-pressed', String(b.dataset.palette === p)));
    store.set('dl-palette', p);
  };
  const modal = () => document.getElementById('about-modal');
  const openAbout = () => {
    const m = modal(); if (!m) return;
    m.classList.add('open');
    const x = m.querySelector('.modal-x'); if (x) x.focus();
  };
  const closeAbout = () => { const m = modal(); if (m) m.classList.remove('open'); };
  const algorithmModal = () => document.getElementById('algorithm-modal');
  const openAlgorithm = (name) => {
    const m = algorithmModal(); if (!m) return;
    const data = algorithmInfo[name] || {
      steps: ["Collect answers from the selected models.", "Combine those answers with one voting rule.", "Return the combined digit."],
      example: "Three models choose 7 and two models choose 1.",
      info: "An ensemble combines several algorithms to improve the overall decision.",
    strength: "Combining multiple viewpoints can reduce isolated mistakes.",
    limits: "The ensemble can inherit shared mistakes from every model in the group.",
    };
    m.querySelector('#algorithm-title').textContent = name;
    m.querySelector('#algorithm-example').textContent = data.example;
    m.querySelector('#algorithm-info').textContent = data.info;
    m.querySelector('#algorithm-strength').textContent = data.strength;
    m.querySelector('#algorithm-limits').textContent = data.limits;
    const steps = m.querySelector('#algorithm-steps');
    steps.replaceChildren();
    data.steps.forEach((step) => {
      const li = document.createElement('li');
      li.textContent = step;
      steps.appendChild(li);
    });
    m.classList.add('open');
    m.querySelector('.modal-x').focus();
  };
  const closeAlgorithm = () => { const m = algorithmModal(); if (m) m.classList.remove('open'); };

  const m = modal();
  if (m && m.parentElement !== document.body) document.body.appendChild(m);
  const am = algorithmModal();
  if (am && am.parentElement !== document.body) document.body.appendChild(am);

  const known = Array.from(document.querySelectorAll('.sw[data-palette]')).map((b) => b.dataset.palette);
  const savedPalette = store.get('dl-palette');
  const prefersDark = window.matchMedia && matchMedia('(prefers-color-scheme: dark)').matches;
  setMode(store.get('dl-mode') || (prefersDark ? 'dark' : 'light'));
  setPalette(known.includes(savedPalette) ? savedPalette : 'bubblegum');

  // some Gradio versions open the canvas with no tool selected: pick the brush so drawing works at once
  const pickBrush = (tries) => {
    const b = document.querySelector('.stage-canvas button[aria-label="Brush"], .stage-canvas button[title="Brush"]');
    if (b) b.click();
    else if (tries > 0) setTimeout(() => pickBrush(tries - 1), 300);
  };
  setTimeout(() => pickBrush(20), 600);

  if (window.__digitLabWired) return;
  window.__digitLabWired = true;
  // capture phase, so the canvas toolbar cannot hide the click from us
  document.addEventListener('click', (e) => {
    // clearing resets the canvas tools, so pick the brush again afterwards
    if (e.target.closest('.stage-canvas button[aria-label="Clear canvas"]')) {
      setTimeout(() => pickBrush(20), 900);
    }
  }, true);
  document.addEventListener('click', (e) => {
    const sw = e.target.closest('.sw[data-palette]');
    if (sw) { setPalette(sw.dataset.palette); return; }
    const info = e.target.closest('.algo-info');
    if (info) { openAlgorithm(info.dataset.algorithm); return; }
    const act = e.target.closest('[data-action]');
    if (act) {
      const a = act.dataset.action;
      if (a === 'mode') setMode(root.dataset.mode === 'dark' ? 'light' : 'dark');
      else if (a === 'about') openAbout();
      else if (a === 'close') closeAbout();
      else if (a === 'close-algorithm') closeAlgorithm();
      return;
    }
    if (e.target.classList && e.target.classList.contains('modal')) {
      closeAbout();
      closeAlgorithm();
    }
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') { closeAbout(); closeAlgorithm(); }
  });
}
"""
