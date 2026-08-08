"""
report.py
=========
Builds a single self-contained output/report.html.

Design brief: dense, instrument-panel aesthetic (Linear / Bloomberg Terminal),
IBM Plex Sans + IBM Plex Mono, slate-on-paper palette, status conveyed by a glyph
AND a label (never color alone). No hero banner, no gradients, no emoji.

Everything the report needs is inlined: SVG charts are rendered server-side with
matplotlib; the cross-correlation explorer is vanilla JS reading an embedded JSON
blob. The one external dependency is the IBM Plex webfont (Google Fonts); if the
viewer is offline it degrades to a clean system stack. This is noted in the report.
"""

import io
import json
import html

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- palette ---------------------------------------------------------------
PAPER = "#FAF9F7"
INK = "#1A1D21"
SLATE = "#3A4148"
MUTED = "#8A8F98"
RULE = "#E4E2DD"
LEAD = "#B45309"    # amber-700  (actionable)
COINC = "#334155"   # slate-700
LAGC = "#7A828C"    # muted
NONEC = "#B7BCC3"

GLYPH = {"leading": "▲", "coincident": "●", "lagging": "▽", "none": "·"}
COLOR = {"leading": LEAD, "coincident": COINC, "lagging": LAGC, "none": NONEC}

plt.rcParams.update({
    "figure.facecolor": PAPER, "axes.facecolor": PAPER,
    "savefig.facecolor": PAPER, "font.size": 9,
    "axes.edgecolor": RULE, "axes.labelcolor": SLATE,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": RULE, "grid.linewidth": 0.6,
    "font.family": "DejaVu Sans",
})


def _svg(fig):
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    s = buf.getvalue()
    return s[s.index("<svg"):]  # strip XML declaration


def ccf_small_multiples(results):
    sig = [r for r in results if r.classification != "none"]
    if not sig:
        return "<p class='muted'>No significant relationships to plot.</p>"
    n = len(sig)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.3 * rows), squeeze=False)
    for i, r in enumerate(sig):
        ax = axes[i // cols][i % cols]
        lags = np.array(r.lags); ccf = np.array(r.ccf)
        ax.axhline(0, color=RULE, lw=0.8)
        ax.axvspan(-1, 1, color=RULE, alpha=0.5)          # coincident band
        ax.vlines(lags, 0, ccf, color=SLATE, lw=1.2)
        ax.plot(r.peak_lag, r.peak_corr, "o", color=COLOR[r.classification], ms=6)
        ax.set_title(f"{r.theme} \u2192 {r.metric}", fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel("lag (days): theme leads \u2192", fontsize=7)
        ax.tick_params(labelsize=7)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.tight_layout()
    return _svg(fig)


def overlay_chart(theme_df, metric_df, r, days=140):
    """Show the star leading indicator: theme volume vs metric, z-scored,
    on a slice, so the visual lead is obvious."""
    idx = theme_df.index.intersection(metric_df.index)[-days:]
    t = theme_df.loc[idx, r.theme]
    m = metric_df.loc[idx, r.metric]
    tz = (t - t.mean()) / t.std()
    mz = (m - m.mean()) / m.std()
    fig, ax = plt.subplots(figsize=(10.5, 2.9))
    ax.plot(idx, tz, color=LEAD, lw=1.6, label=f"{r.theme} complaints (z)")
    ax.plot(idx, mz, color=COINC, lw=1.4, ls="--", label=f"{r.metric} (z)")
    ax.set_title(f"{r.theme} complaints lead {r.metric} by ~{r.peak_lag} days",
                 fontsize=9.5, color=INK, loc="left")
    ax.legend(loc="upper right", fontsize=7.5, frameon=False)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    return _svg(fig)


def status_pill(cls):
    return (f"<span class='pill' style='color:{COLOR[cls]}'>"
            f"<span class='g'>{GLYPH[cls]}</span>{cls}</span>")


def build_report(theme_df, metric_df, results, leading, backtest_results,
                 validation, tfidf_terms, other_share, gt, out_path="output/report.html"):

    # ---- embed CCF data for the interactive explorer ----------------------
    explorer = {}
    for r in results:
        explorer.setdefault(r.theme, {})[r.metric] = {
            "lags": r.lags, "ccf": r.ccf,
            "peak_lag": r.peak_lag, "peak_corr": r.peak_corr,
            "q": r.q_value, "cls": r.classification,
            "granger_p": None if r.granger_p != r.granger_p else r.granger_p,
        }
    themes = sorted(explorer.keys())
    metrics = gt["metrics"]

    # ---- leading indicators table -----------------------------------------
    if leading:
        lead_rows = "".join(
            f"<tr><td>{status_pill('leading')}</td><td class='mono'>{r.theme}</td>"
            f"<td class='mono'>{r.metric}</td><td class='mono num'>{r.peak_lag:+d}d</td>"
            f"<td class='mono num'>{r.peak_corr:+.2f}</td>"
            f"<td class='mono num'>{r.q_value:.3f}</td>"
            f"<td class='mono num'>{'-' if r.granger_p!=r.granger_p else f'{r.granger_p:.3f}'}</td></tr>"
            for r in leading)
    else:
        lead_rows = "<tr><td colspan=7 class='muted'>None found.</td></tr>"

    # ---- full findings table ----------------------------------------------
    sig = [r for r in results if r.classification != "none"]
    sig.sort(key=lambda r: (r.classification != "leading", r.q_value))
    find_rows = "".join(
        f"<tr><td>{status_pill(r.classification)}</td><td class='mono'>{r.theme}</td>"
        f"<td class='mono'>{r.metric}</td><td class='mono num'>{r.peak_lag:+d}d</td>"
        f"<td class='mono num'>{r.peak_corr:+.2f}</td><td class='mono num'>{r.q_value:.3f}</td></tr>"
        for r in sig)

    # ---- validation scorecard ---------------------------------------------
    v = validation
    vdetail = "".join(
        f"<tr><td class='mono'>{d['theme']}</td><td class='mono'>{d['metric']}</td>"
        f"<td>{status_pill(d['true_relation'])}<span class='mono num'> {'' if d['true_lag'] is None else f'{d['true_lag']:+d}d'}</span></td>"
        f"<td>{('missed' if d['found_relation']=='missed' else status_pill(d['found_relation']))}"
        f"<span class='mono num'> {'' if d['found_lag'] is None else f'{d['found_lag']:+d}d'}</span></td>"
        f"<td class='mono'>{d['strength']}</td>"
        f"<td class='mono'>{'\u2713' if d['correct'] else ('\u2014' if d['strength'] in ('weak',) else '\u2717')}</td></tr>"
        for d in v["detail"])
    fp_rows = "".join(
        f"<tr><td class='mono'>{f['theme']}</td><td class='mono'>{f['metric']}</td>"
        f"<td class='mono'>{f['reason']}</td></tr>" for f in v["false_positives"]) \
        or "<tr><td colspan=3 class='muted'>None \u2014 no decoys or spurious pairs were flagged.</td></tr>"

    # ---- backtest table ----------------------------------------------------
    if backtest_results:
        bt_rows = "".join(
            f"<tr><td class='mono'>{b['theme']}</td><td class='mono'>{b['metric']}</td>"
            f"<td class='mono num'>{b['lead']:+d}d</td><td class='mono num'>{b['n_alerts']}</td>"
            f"<td class='mono num'>{b['hits']}</td><td class='mono num'>{b['false_alarms']}</td>"
            f"<td class='mono num'>{'-' if b['precision'] is None else f'{b['precision']:.2f}'}</td>"
            f"<td class='mono num'>{'-' if b['base_rate'] is None else f'{b['base_rate']:.2f}'}</td>"
            f"<td class='mono num'>{'-' if b['lift'] is None else f'{b['lift']:.1f}x'}</td>"
            f"<td class='mono num'>{'-' if b['median_realized_lead'] is None else f'{b['median_realized_lead']}d'}</td>"
            f"<td>{'<span class=yes>actionable</span>' if b['actionable'] else '<span class=no>not actionable</span>'}</td></tr>"
            for b in backtest_results)
    else:
        bt_rows = "<tr><td colspan=11 class='muted'>No leading indicators to backtest.</td></tr>"

    # ---- tfidf validation --------------------------------------------------
    tfidf_rows = "".join(
        f"<tr><td class='mono'>{k}</td><td class='mono muted'>{', '.join(vv)}</td></tr>"
        for k, vv in tfidf_terms.items())

    # ---- charts ------------------------------------------------------------
    star = leading[0] if leading else (sig[0] if sig else None)
    overlay_svg = overlay_chart(theme_df, metric_df, star) if star else ""
    ccf_svg = ccf_small_multiples(results)

    recall_pct = f"{v['recall']*100:.0f}%" if v['recall'] == v['recall'] else "-"
    prec_pct = f"{v['precision']*100:.0f}%" if v['precision'] == v['precision'] else "-"

    window = f"{gt['start_date']} + {gt['n_days']}d daily"
    train = gt["train_days"]; hold = gt["n_days"] - gt["train_days"]

    data_json = json.dumps({"themes": themes, "metrics": metrics, "ccf": explorer})

    html_doc = f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Leading-Indicator Engine \u2014 {html.escape(gt['carrier'])}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root {{
  --paper:{PAPER}; --ink:{INK}; --slate:{SLATE}; --muted:{MUTED}; --rule:{RULE};
  --lead:{LEAD}; --coinc:{COINC};
}}
* {{ box-sizing:border-box; }}
body {{
  margin:0; background:var(--paper); color:var(--ink);
  font-family:"IBM Plex Sans", ui-sans-serif, -apple-system, "Segoe UI", system-ui, sans-serif;
  font-size:14px; line-height:1.5; -webkit-font-smoothing:antialiased;
}}
.wrap {{ max-width:1120px; margin:0 auto; padding:0 28px 80px; }}
.mono {{ font-family:"IBM Plex Mono", ui-monospace, "Consolas", monospace; }}
.num {{ font-variant-numeric:tabular-nums; text-align:right; }}
.muted {{ color:var(--muted); }}

/* masthead */
header {{ border-bottom:2px solid var(--ink); padding:26px 0 14px; margin-bottom:2px; }}
.kicker {{ font-family:"IBM Plex Mono",monospace; font-size:11px; letter-spacing:.14em;
  text-transform:uppercase; color:var(--muted); }}
h1 {{ font-size:26px; font-weight:600; margin:6px 0 2px; letter-spacing:-.01em; }}
.sub {{ color:var(--slate); font-size:13px; }}
.meta {{ display:flex; flex-wrap:wrap; gap:0; margin-top:16px;
  border:1px solid var(--rule); }}
.meta div {{ padding:8px 14px; border-right:1px solid var(--rule); }}
.meta .k {{ font-family:"IBM Plex Mono",monospace; font-size:10px; letter-spacing:.1em;
  text-transform:uppercase; color:var(--muted); }}
.meta .val {{ font-family:"IBM Plex Mono",monospace; font-size:13px; color:var(--ink); }}
.tag {{ display:inline-block; font-family:"IBM Plex Mono",monospace; font-size:11px;
  border:1px solid var(--lead); color:var(--lead); padding:2px 7px; letter-spacing:.08em; }}

section {{ margin-top:40px; }}
.eyebrow {{ font-family:"IBM Plex Mono",monospace; font-size:11px; letter-spacing:.14em;
  text-transform:uppercase; color:var(--muted); margin-bottom:2px; }}
h2 {{ font-size:18px; font-weight:600; margin:2px 0 4px; letter-spacing:-.01em; }}
.lede {{ color:var(--slate); max-width:70ch; margin:0 0 16px; }}

/* scorecard */
.cards {{ display:grid; grid-template-columns:repeat(4,1fr); gap:0; border:1px solid var(--rule); }}
.card {{ padding:16px 18px; border-right:1px solid var(--rule); }}
.card:last-child {{ border-right:0; }}
.card .n {{ font-family:"IBM Plex Mono",monospace; font-size:30px; font-weight:500;
  letter-spacing:-.02em; line-height:1; }}
.card .l {{ font-size:12px; color:var(--muted); margin-top:6px; }}

table {{ width:100%; border-collapse:collapse; margin-top:8px; font-size:13px; }}
th {{ text-align:left; font-family:"IBM Plex Mono",monospace; font-size:10.5px;
  letter-spacing:.09em; text-transform:uppercase; color:var(--muted);
  border-bottom:1px solid var(--ink); padding:8px 10px; }}
th.num {{ text-align:right; }}
td {{ padding:7px 10px; border-bottom:1px solid var(--rule); vertical-align:baseline; }}
tr:hover td {{ background:#F1EFEA; }}
.pill {{ font-family:"IBM Plex Mono",monospace; font-size:12px; font-weight:500;
  white-space:nowrap; }}
.pill .g {{ display:inline-block; width:1.1em; }}
.yes {{ color:var(--lead); font-family:"IBM Plex Mono",monospace; font-size:12px; }}
.no {{ color:var(--muted); font-family:"IBM Plex Mono",monospace; font-size:12px; }}

svg {{ max-width:100%; height:auto; }}
.chart {{ border:1px solid var(--rule); padding:10px; margin-top:12px; background:var(--paper); }}

.explorer {{ border:1px solid var(--rule); padding:16px; margin-top:12px; }}
.controls {{ display:flex; gap:14px; flex-wrap:wrap; align-items:flex-end; margin-bottom:6px; }}
.controls label {{ display:block; font-family:"IBM Plex Mono",monospace; font-size:10px;
  letter-spacing:.1em; text-transform:uppercase; color:var(--muted); margin-bottom:4px; }}
select {{ font-family:"IBM Plex Mono",monospace; font-size:13px; padding:6px 8px;
  border:1px solid var(--rule); background:#fff; color:var(--ink); border-radius:0; }}
#reading {{ font-family:"IBM Plex Mono",monospace; font-size:13px; margin-left:auto; }}
.note {{ border-left:2px solid var(--rule); padding:2px 0 2px 14px; color:var(--slate);
  max-width:74ch; margin:10px 0; }}
.footer {{ margin-top:56px; padding-top:16px; border-top:1px solid var(--rule);
  font-size:12px; color:var(--muted); }}
@media (max-width:720px) {{ .cards {{ grid-template-columns:repeat(2,1fr); }}
  .meta div {{ border-bottom:1px solid var(--rule); }} }}
</style></head>
<body><div class="wrap">

<header>
  <div class="kicker">Operational Risk \u00b7 Voice-of-Customer Analytics</div>
  <h1>Leading-Indicator Engine</h1>
  <div class="sub">Which complaint themes move <em>before</em> operations break \u2014 and by how many days.</div>
  <div class="meta">
    <div><div class="k">Carrier</div><div class="val">{html.escape(gt['carrier'])}</div></div>
    <div><div class="k">Window</div><div class="val">{window}</div></div>
    <div><div class="k">Discovery / Holdout</div><div class="val">{train}d / {hold}d</div></div>
    <div><div class="k">Data</div><div class="val"><span class="tag">SYNTHETIC \u00b7 PLANTED SIGNAL</span></div></div>
  </div>
</header>

<div class="note" style="margin-top:18px">
  <strong>Read this first.</strong> The data is synthetic. Known lead/lag relationships were
  planted into it, and the analysis code never reads that ground truth \u2014 it recovers the
  structure from the series alone. The scorecard below reports how well it did, misses and
  false positives included. Swapping in real DOT on-time data + real complaint text is the
  productionization step (see the limitations note at the end).
</div>

<section>
  <div class="eyebrow">01 \u2014 Rediscovery scorecard</div>
  <h2>Did the engine find the planted structure?</h2>
  <div class="cards">
    <div class="card"><div class="n">{recall_pct}</div><div class="l">Recall on detectable<br>relationships ({v['detectable_hits']}/{v['detectable_total']})</div></div>
    <div class="card"><div class="n">{prec_pct}</div><div class="l">Precision<br>({v['n_significant_found']-v['n_false_positives']}/{v['n_significant_found']} findings real)</div></div>
    <div class="card"><div class="n mono">{v['n_false_positives']}</div><div class="l">False positives<br>(incl. decoy themes)</div></div>
    <div class="card"><div class="n mono">{len(leading)}</div><div class="l">Actionable leading<br>indicators surfaced</div></div>
  </div>
</section>

<section>
  <div class="eyebrow">02 \u2014 The answer</div>
  <h2>Leading indicators \u2014 watch these</h2>
  <p class="lede">Complaint themes whose spikes precede a measurable operational deterioration.
  Lag is the lead time in days; q is the false-discovery-adjusted significance; Granger p is a
  secondary predictive check.</p>
  <table><thead><tr><th>Signal</th><th>Complaint theme</th><th>Operational metric</th>
    <th class="num">Lead</th><th class="num">Corr</th><th class="num">q (FDR)</th><th class="num">Granger p</th></tr></thead>
    <tbody>{lead_rows}</tbody></table>
</section>

<section>
  <div class="eyebrow">03 \u2014 The star signal</div>
  <h2>Complaints move first</h2>
  <div class="chart">{overlay_svg}</div>
</section>

<section>
  <div class="eyebrow">04 \u2014 Out-of-sample test</div>
  <h2>Would the alert have warned you? (holdout window)</h2>
  <p class="lede">Alerts fire when a leading theme spikes; a hit means the predicted metric actually
  deteriorated near the expected day. Precision is compared to the metric's own base rate \u2014
  lift &gt; 1x means the signal beats chance. If it doesn't, it's marked not actionable.</p>
  <table><thead><tr><th>Theme</th><th>Metric</th><th class="num">Lead</th><th class="num">Alerts</th>
    <th class="num">Hits</th><th class="num">False</th><th class="num">Prec</th><th class="num">Base</th>
    <th class="num">Lift</th><th class="num">Realized</th><th>Verdict</th></tr></thead>
    <tbody>{bt_rows}</tbody></table>
</section>

<section>
  <div class="eyebrow">05 \u2014 Explore</div>
  <h2>Cross-correlation explorer</h2>
  <p class="lede">Pick any theme and metric to see the full cross-correlation curve. The shaded band
  is the coincident zone; the marked point is the peak. Positive lag = theme leads.</p>
  <div class="explorer">
    <div class="controls">
      <div><label>Complaint theme</label><select id="selTheme"></select></div>
      <div><label>Operational metric</label><select id="selMetric"></select></div>
      <div id="reading"></div>
    </div>
    <svg id="ccf" viewBox="0 0 900 260" preserveAspectRatio="xMidYMid meet"></svg>
  </div>
</section>

<section>
  <div class="eyebrow">06 \u2014 All significant findings</div>
  <h2>Full relationship register</h2>
  <table><thead><tr><th>Signal</th><th>Theme</th><th>Metric</th>
    <th class="num">Lag</th><th class="num">Corr</th><th class="num">q (FDR)</th></tr></thead>
    <tbody>{find_rows}</tbody></table>
  <div class="chart" style="margin-top:16px">{ccf_svg}</div>
</section>

<section>
  <div class="eyebrow">07 \u2014 Honesty check</div>
  <h2>Discovered vs planted</h2>
  <table><thead><tr><th>Theme</th><th>Metric</th><th>Planted</th><th>Found</th>
    <th>Strength</th><th class="num">OK</th></tr></thead>
    <tbody>{vdetail}</tbody></table>
  <h2 style="margin-top:26px; font-size:15px">False positives</h2>
  <table><thead><tr><th>Theme</th><th>Metric</th><th>Reason</th></tr></thead><tbody>{fp_rows}</tbody></table>
  <div class="note" style="margin-top:18px">Theme assignment uses a transparent keyword
  taxonomy, not an LLM \u2014 chosen for reproducibility. {other_share*100:.1f}% of complaints fell
  outside all buckets and were excluded. TF-IDF top terms per bucket (a coherence check):</div>
  <table><thead><tr><th>Theme</th><th>Top TF-IDF terms</th></tr></thead><tbody>{tfidf_rows}</tbody></table>
</section>

<div class="footer">
  <strong>Method.</strong> Series first-differenced and standardized before cross-correlation to
  strip shared trend and autocorrelation. Significance by circular-shift permutation
  ({2000} rotations) preserving each series' autocorrelation; Benjamini\u2013Hochberg FDR across all
  theme\u00d7metric pairs; Granger causality as a secondary check on leading candidates. Effect-size
  floor |r|\u22650.15. A leading correlation is a <em>watch signal</em>, not proof of causation.<br><br>
  Webfont: IBM Plex (Google Fonts); degrades to a system stack offline. Full assumptions and
  limitations in <span class="mono">docs/ASSUMPTIONS.md</span> and <span class="mono">docs/LIMITATIONS.md</span>.
</div>

</div>
<script>
const DATA = {data_json};
const T = DATA.themes, M = DATA.metrics;
const st = document.getElementById('selTheme'), sm = document.getElementById('selMetric');
T.forEach(t => {{ const o=document.createElement('option'); o.value=o.textContent=t; st.appendChild(o); }});
M.forEach(m => {{ const o=document.createElement('option'); o.value=o.textContent=m; sm.appendChild(o); }});
const GC = {{leading:'{LEAD}', coincident:'{COINC}', lagging:'{LAGC}', none:'{NONEC}'}};
const GG = {{leading:'\u25b2', coincident:'\u25cf', lagging:'\u25bd', none:'\u00b7'}};

function draw() {{
  const t = st.value, m = sm.value;
  const rec = (DATA.ccf[t]||{{}})[m];
  const svg = document.getElementById('ccf');
  const rd = document.getElementById('reading');
  while (svg.firstChild) svg.removeChild(svg.firstChild);
  if (!rec) return;
  const W=900,H=260,padL=44,padR=16,padT=16,padB=34;
  const lags=rec.lags, ccf=rec.ccf;
  const xmin=Math.min(...lags), xmax=Math.max(...lags);
  const ymax=Math.max(0.2, Math.max(...ccf.map(Math.abs)));
  const x = k => padL + (k-xmin)/(xmax-xmin)*(W-padL-padR);
  const y = v => padT + (1-(v+ymax)/(2*ymax))*(H-padT-padB);
  const NS='http://www.w3.org/2000/svg';
  function line(x1,y1,x2,y2,col,w,dash){{const l=document.createElementNS(NS,'line');
    l.setAttribute('x1',x1);l.setAttribute('y1',y1);l.setAttribute('x2',x2);l.setAttribute('y2',y2);
    l.setAttribute('stroke',col);l.setAttribute('stroke-width',w||1);if(dash)l.setAttribute('stroke-dasharray',dash);svg.appendChild(l);}}
  function txt(xx,yy,s,col,anchor,size){{const e=document.createElementNS(NS,'text');
    e.setAttribute('x',xx);e.setAttribute('y',yy);e.setAttribute('fill',col||'{MUTED}');
    e.setAttribute('text-anchor',anchor||'middle');e.setAttribute('font-size',size||11);
    e.setAttribute('font-family','IBM Plex Mono, monospace');e.textContent=s;svg.appendChild(e);}}
  // coincident band
  const bx1=x(-1),bx2=x(1);const band=document.createElementNS(NS,'rect');
  band.setAttribute('x',bx1);band.setAttribute('y',padT);band.setAttribute('width',bx2-bx1);
  band.setAttribute('height',H-padT-padB);band.setAttribute('fill','{RULE}');band.setAttribute('opacity','0.6');svg.appendChild(band);
  line(padL,y(0),W-padR,y(0),'{SLATE}',1);          // zero axis
  line(x(0),padT,x(0),H-padB,'{RULE}',1,'3 3');      // lag=0
  // stems
  const col=GC[rec.cls]||'{SLATE}';
  for(let i=0;i<lags.length;i++){{ line(x(lags[i]),y(0),x(lags[i]),y(ccf[i]),'{SLATE}',1.4); }}
  // peak marker
  const pc=document.createElementNS(NS,'circle');pc.setAttribute('cx',x(rec.peak_lag));
  pc.setAttribute('cy',y(rec.peak_corr));pc.setAttribute('r',5);pc.setAttribute('fill',col);svg.appendChild(pc);
  // axis ticks
  for(let k=xmin;k<=xmax;k+=2) txt(x(k),H-padB+16,k,'{MUTED}','middle',10);
  txt(padL-8,y(ymax)+4,(+ymax).toFixed(1),'{MUTED}','end',10);
  txt(padL-8,y(0)+4,'0','{MUTED}','end',10);
  txt(padL-8,y(-ymax)+4,(-ymax).toFixed(1),'{MUTED}','end',10);
  txt(W-padR, padT+6, 'positive lag = theme leads','{MUTED}','end',10);
  const gp = rec.granger_p==null?'\u2014':rec.granger_p.toFixed(3);
  rd.innerHTML = "<span style='color:"+col+"'>"+ (GG[rec.cls]||'') +" "+rec.cls+"</span>"+
    " &nbsp; peak lag <b>"+(rec.peak_lag>=0?'+':'')+rec.peak_lag+"d</b>"+
    " &nbsp; r <b>"+(rec.peak_corr>=0?'+':'')+rec.peak_corr.toFixed(2)+"</b>"+
    " &nbsp; q <b>"+rec.q.toFixed(3)+"</b>";
}}
st.addEventListener('change',draw); sm.addEventListener('change',draw);
// default to the star leading indicator if present
(function(){{ let best=null;
  for(const t of T) for(const m of M){{const r=(DATA.ccf[t]||{{}})[m];
    if(r&&r.cls==='leading'&&(!best||r.peak_lag>best.pl)) best={{t,m,pl:r.peak_lag}};}}
  if(best){{st.value=best.t; sm.value=best.m;}} draw();
}})();
</script>
</body></html>"""

    import os
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_doc)
    return out_path
