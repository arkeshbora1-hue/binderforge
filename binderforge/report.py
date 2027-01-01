"""Funnel reporting: what survived, and what killed the rest.

The attrition attribution is the substance here. Two numbers are reported per
filter and they mean different things:

  killed    designs for which this was the FIRST failing filter at its gate.
            These sum to the gate's total kill count.
  alone     designs this filter would have rejected on its own, ignoring the
            others. Always >= killed. A filter with a large `alone` but a tiny
            `killed` is redundant: something cheaper already caught them.

Reading both tells you whether a gate is doing independent work or simply
re-testing what an earlier filter already decided.
"""

from __future__ import annotations

import html
import os

import numpy as np

BAR_W = 46


def _bar(frac, width=BAR_W, ch="#"):
    n = int(round(max(0.0, min(1.0, frac)) * width))
    return ch * n + "." * (width - n)


def _fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, float):
        if v != v:
            return "n/a"
        return f"{v:.{nd}f}"
    return str(v)


def funnel_lines(res, target):
    """The funnel as text lines."""
    L = []
    n0 = max(len(res.all_records), 1)
    prov = res.provenance

    L.append("=" * 78)
    L.append(f"BINDER DESIGN FUNNEL   target: {res.target}")
    L.append("=" * 78)
    L.append(f"  target PDB        {prov.get('target_pdb')} "
             f"chain {prov.get('receptor_chain')}")
    L.append(f"  hotspots          {', '.join(prov.get('hotspots', []))}")
    L.append(f"  epitope           {len(prov.get('epitope', []))} residues")
    L.append(f"  backbones         {prov.get('n_backbones_requested')} "
             f"requested, {n0} built")
    L.append(f"  generator         {prov.get('backbone_generator')}")
    L.append(f"  inverse folding   {prov.get('inverse_folding')}")
    sp = prov.get("refold_is_structure_prediction")
    L.append(f"  refold backend    {prov.get('refold_backend')}"
             f"{'' if sp else '   [PROXY - not structure prediction]'}")
    L.append("")

    nat = prov.get("native_control")
    if nat:
        L.append("  native positive control (the target's own binder):")
        L.append(f"    dSASA {nat.get('dsasa_total', 0):.0f} A^2   "
                 f"ddg_proxy {nat.get('ddg_proxy', 0):.2f}   "
                 f"hotspot_cov {nat.get('hotspot_coverage', 0):.2f}   "
                 f"clashes {nat.get('clashes', 0):.0f}")
        L.append("    (filters marked (native) are calibrated against this)")
        L.append("")

    # ---- the funnel ------------------------------------------------
    L.append("-" * 78)
    L.append("FUNNEL")
    L.append("-" * 78)
    L.append(f"  {'stage':<22s}{'in':>7s}{'out':>7s}{'kill':>7s}  "
             f"{'% of input':>10s}")
    L.append(f"  {'input':<22s}{'':>7s}{n0:>7d}{'':>7s}  {100.0:>9.1f}%")
    for rep in res.stage_reports:
        L.append(f"  {rep['stage']:<22s}{rep['n_in']:>7d}{rep['n_out']:>7d}"
                 f"{rep['n_killed']:>7d}  "
                 f"{100.0*rep['n_out']/n0:>9.2f}%")
    L.append("")

    # ---- visual ----------------------------------------------------
    L.append(f"  {'input':<22s}|{_bar(1.0)}| {n0}")
    for rep in res.stage_reports:
        L.append(f"  {rep['stage']:<22s}|{_bar(rep['n_out']/n0)}| "
                 f"{rep['n_out']}")
    L.append("")

    # ---- per-stage attribution --------------------------------------
    L.append("-" * 78)
    L.append("WHAT KILLED EACH STAGE")
    L.append("  killed = first failing filter   alone = would reject on its own")
    L.append("-" * 78)
    for rep in res.stage_reports:
        L.append("")
        L.append(f"  [{rep['stage']}]  {rep['n_in']} -> {rep['n_out']}  "
                 f"({rep.get('seconds', 0.0):.1f}s)")
        if rep.get("description"):
            L.append(f"    {rep['description']}")
        if not rep["filters"]:
            L.append(f"    (no filters; selection only)")
        rat = {f["label"]: f["rationale"] for f in rep["filters"]}
        order = sorted(rep["killed_by_filter"].items(),
                       key=lambda kv: -kv[1])
        if order:
            L.append(f"    {'filter':<34s}{'killed':>8s}{'alone':>8s}")
            for lab, k in order:
                a = rep["would_kill_alone"].get(lab, 0)
                L.append(f"    {lab:<34s}{k:>8d}{a:>8d}")
            for lab, k in order:
                why = rat.get(lab, "")
                if why:
                    L.append(f"      - {lab}:")
                    for chunk in _wrap(why, 68):
                        L.append(f"          {chunk}")
        if rep.get("n_capped"):
            L.append(f"    rank cap removed {rep['n_capped']} "
                     f"({rep.get('cap')})")
    L.append("")

    if prov.get("cost_cap_note"):
        L.append(f"  note: {prov['cost_cap_note']}")
        L.append("")

    # ---- survivors ---------------------------------------------------
    L.append("-" * 78)
    L.append(f"FINAL PANEL  ({len(res.survivors)} designs)")
    L.append("-" * 78)
    cols = [("design_id", 17), ("length", 7), ("dsasa_total", 11),
            ("ddg_proxy", 10), ("hotspot_coverage", 10), ("mpnn_nll", 9),
            ("iface_hydrophobic_frac", 8)]
    L.append("  " + "".join(f"{c[:w-1]:<{w}s}" for c, w in cols))
    for r in res.survivors:
        row = ""
        for c, w in cols:
            v = r.get(c)
            txt = v if isinstance(v, str) else _fmt(
                float(v) if v is not None else None,
                0 if c in ("length", "dsasa_total") else 2)
            row += f"{txt:<{w}s}"
        L.append("  " + row)
    L.append("")
    for i, r in enumerate(res.survivors, 1):
        L.append(f"  {i}. {r['design_id']}  "
                 f"{r.get('n_helices')}-helix, {r.get('length')} aa")
        L.append(f"     {r['sequence']}")
        L.append(f"     dSASA {_fmt(r.get('dsasa_total'),0)} A^2 | "
                 f"ddg {_fmt(r.get('ddg_proxy'))} | "
                 f"hotspot_cov {_fmt(r.get('hotspot_coverage'))} | "
                 f"contacts {_fmt(r.get('n_contacts'),0)} | "
                 f"MPNN nll {_fmt(r.get('mpnn_nll'),3)}")
        fb = r.get("fold_backend", "n/a")
        if r.get("is_structure_prediction"):
            L.append(f"     refold {fb}: pLDDT {_fmt(r.get('plddt'),1)}, "
                     f"scRMSD {_fmt(r.get('scrmsd'))} A")
        else:
            L.append(f"     refold {fb} [PROXY]: confidence "
                     f"{_fmt(r.get('fold_confidence_proxy'))}, "
                     f"helix propensity {_fmt(r.get('helix_propensity'))}, "
                     f"monomer nll {_fmt(r.get('monomer_nll'),3)}")
    L.append("")

    # ---- caveats -------------------------------------------------------
    L.append("-" * 78)
    L.append("WHAT THESE NUMBERS ARE AND ARE NOT")
    L.append("-" * 78)
    for c in _caveats(prov):
        L.append(f"  - {c}")
    L.append("")
    t = res.timings
    L.append(f"  timings: gen+dock {t.get('generate_dock',0):.1f}s | "
             f"design {t.get('design',0):.1f}s | "
             f"refold {t.get('refold',0):.1f}s | "
             f"total {t.get('total',0):.1f}s")
    L.append("=" * 78)
    return L


def _wrap(s, w):
    words = s.split()
    out, cur = [], ""
    for wd in words:
        if len(cur) + len(wd) + 1 > w:
            out.append(cur); cur = wd
        else:
            cur = (cur + " " + wd).strip()
    if cur:
        out.append(cur)
    return out


def _caveats(prov):
    c = []
    if not prov.get("refold_is_structure_prediction"):
        c.append("NO structure prediction ran. Stage 4 used a local triage "
                 "proxy built from secondary-structure propensity and "
                 "ProteinMPNN monomer likelihood. It can reject sequences "
                 "that plainly fail to encode their designed fold; it CANNOT "
                 "confirm one does. No scRMSD or pLDDT exists for these "
                 "designs, so the usual scRMSD<2A / pLDDT>80 criteria are "
                 "unenforced. This is the single largest gap between this run "
                 "and a real campaign.")
    else:
        c.append("Stage 4 ran real structure prediction (ESMFold). scRMSD is "
                 "measured against the designed backbone and pLDDT is the "
                 "model's own confidence; both filters are enforced. ESMFold "
                 "reproduces villin HP36 to 2.12 A against its crystal "
                 "structure, which is the accuracy check behind these "
                 "numbers. It predicts the binder as a monomer, so it tests "
                 "whether the sequence encodes the designed fold - it does "
                 "not test whether the complex forms.")
    c.append("Backbones come from a parametric helical-bundle generator, not "
             "RFdiffusion, so the topology space explored is narrower "
             "(2-4 helix bundles only) and contains no beta or mixed folds.")
    c.append("Interface metrics are centroid-mode: one pseudo-atom per side "
             "chain. Buried area, contacts and hydrophobic burial are "
             "meaningful; Lawrence-Colman shape complementarity and "
             "buried-unsatisfied-polar counts are not computed because they "
             "require packed rotamers.")
    c.append("ddg_proxy is a transparent weighted sum of interface terms, not "
             "a physics force field and not a Rosetta ddG. Use it to rank "
             "within this run, never to predict an affinity.")
    c.append("No experimental validation. In published campaigns the hit rate "
             "for designs passing filters of this kind is single-digit "
             "percent, so a five-design panel is a starting point for "
             "ordering genes, not a result.")
    return c


def print_funnel(res, target):
    print("\n".join(funnel_lines(res, target)))


def write_text_report(res, target, path):
    with open(path, "w") as fh:
        fh.write("\n".join(funnel_lines(res, target)) + "\n")
    return path


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

_CSS = """
:root{--bg:#0f1117;--fg:#e6e6e6;--mut:#8b93a7;--acc:#5ac8fa;--warn:#ffb020;
--good:#4cd964;--line:#242938;--card:#171a23}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;padding:28px}
h1{font-size:19px;margin:0 0 4px}h2{font-size:15px;margin:28px 0 10px;
color:var(--acc);border-bottom:1px solid var(--line);padding-bottom:6px}
.sub{color:var(--mut);margin-bottom:18px}
table{border-collapse:collapse;width:100%;margin:8px 0 14px}
th,td{text-align:left;padding:5px 9px;border-bottom:1px solid var(--line)}
th{color:var(--mut);font-weight:600}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.card{background:var(--card);border:1px solid var(--line);border-radius:7px;
padding:13px 15px;margin:9px 0}
.bar{height:19px;background:linear-gradient(90deg,var(--acc),#3a7fd5);
border-radius:3px}
.barwrap{background:#0b0d13;border-radius:3px;overflow:hidden}
.seq{word-break:break-all;color:var(--good);font-size:12.5px;
background:#0b0d13;padding:7px 9px;border-radius:4px;margin:6px 0}
.warn{color:var(--warn)}.mut{color:var(--mut)}.good{color:var(--good)}
.tag{display:inline-block;padding:1px 7px;border-radius:10px;font-size:11px;
border:1px solid var(--line);color:var(--mut);margin-left:6px}
.proxy{border-color:var(--warn);color:var(--warn)}
li{margin-bottom:7px}
"""


def _funnel_svg(res, width=760, band=62):
    """The funnel as an SVG, one band per stage.

    Widths use a logarithmic scale. A 10,000 -> 5 funnel on a linear scale
    renders every stage after the first as a hairline, which defeats the
    purpose of drawing it; the true counts are printed on each band.
    """
    n0 = max(len(res.all_records), 1)
    rows = [("input", n0, "", 0.0)]
    for rep in res.stage_reports:
        top = max(rep["killed_by_filter"].items(), key=lambda kv: kv[1],
                  default=("", 0))
        killer = (f"{top[0]}  \u2014 {top[1]}" if top[1]
                  else (rep.get("cap") or ""))
        rows.append((rep["stage"], rep["n_out"], killer, rep["n_killed"]))

    def w(n):
        lo, hi = np.log10(1.0), np.log10(max(n0, 10))
        f = (np.log10(max(n, 1)) - lo) / max(hi - lo, 1e-9)
        return 0.12 + 0.88 * max(f, 0.0)

    h = band * len(rows) + 30
    cx = width * 0.33
    out = [f'<svg viewBox="0 0 {width} {h}" width="100%" '
           f'style="max-width:{width}px">',
           '<defs><linearGradient id="g" x1="0" x2="1">'
           '<stop offset="0" stop-color="#5ac8fa"/>'
           '<stop offset="1" stop-color="#3a7fd5"/></linearGradient></defs>']

    for i, (name, n, killer, killed) in enumerate(rows):
        y = 14 + i * band
        w1 = w(n) * cx * 2
        w2 = w(rows[i + 1][1]) * cx * 2 if i + 1 < len(rows) else w1
        x1 = cx - w1 / 2
        x2 = cx - w2 / 2
        hb = band - 13
        out.append(
            f'<path d="M{x1:.1f},{y:.1f} L{x1+w1:.1f},{y:.1f} '
            f'L{x2+w2:.1f},{y+hb:.1f} L{x2:.1f},{y+hb:.1f} Z" '
            f'fill="url(#g)" opacity="{0.92 - i*0.07:.2f}"/>')
        out.append(
            f'<text x="{cx:.1f}" y="{y+hb*0.62:.1f}" text-anchor="middle" '
            f'fill="#0b0d13" font-size="15" font-weight="700" '
            f'font-family="ui-monospace,monospace">{n:,}</text>')
        out.append(
            f'<text x="10" y="{y+hb*0.62:.1f}" fill="#e6e6e6" font-size="12" '
            f'font-family="ui-monospace,monospace">{html.escape(name)}</text>')
        if killer:
            out.append(
                f'<text x="{cx*2+16:.1f}" y="{y+hb*0.45:.1f}" fill="#8b93a7" '
                f'font-size="11" font-family="ui-monospace,monospace">'
                f'\u2715 {html.escape(killer)}</text>')
            out.append(
                f'<text x="{cx*2+16:.1f}" y="{y+hb*0.45+14:.1f}" '
                f'fill="#5a6072" font-size="10.5" '
                f'font-family="ui-monospace,monospace">'
                f'{killed:,} killed at this gate</text>')
    out.append('</svg>')
    return "\n".join(out)


def write_html_report(res, target, path):
    p = res.provenance
    n0 = max(len(res.all_records), 1)
    e = html.escape
    sp = p.get("refold_is_structure_prediction")

    h = [f"<!doctype html><meta charset=utf-8><title>Funnel - {e(res.target)}"
         f"</title><style>{_CSS}</style>",
         f"<h1>Binder design funnel &mdash; {e(res.target)}</h1>",
         f"<div class=sub>{e(p.get('target_pdb',''))} chain "
         f"{e(str(p.get('receptor_chain')))} &middot; hotspots "
         f"{e(', '.join(p.get('hotspots', [])))} &middot; "
         f"{n0} backbones built</div>"]

    if not sp:
        h.append("<div class=card><b class=warn>No structure prediction "
                 "ran.</b> Stage 4 used a local triage proxy "
                 f"(<code>{e(str(p.get('refold_backend')))}</code>). "
                 "No scRMSD or pLDDT exists for these designs; the usual "
                 "scRMSD&lt;2&Aring; / pLDDT&gt;80 criteria are unenforced.</div>")

    nat = p.get("native_control")
    if nat:
        h.append("<h2>Native positive control</h2><div class=card>"
                 f"The target's own binder scores "
                 f"dSASA <b>{nat.get('dsasa_total',0):.0f}</b> &Aring;&sup2;, "
                 f"ddg_proxy <b>{nat.get('ddg_proxy',0):.2f}</b>, "
                 f"hotspot coverage <b>{nat.get('hotspot_coverage',0):.2f}</b>, "
                 f"clashes <b>{nat.get('clashes',0):.0f}</b>. "
                 "Filters marked <i>(native)</i> are calibrated so this "
                 "structure passes.</div>")

    # funnel
    h.append("<h2>Funnel</h2>")
    h.append(f"<div class=card>{_funnel_svg(res)}"
             "<div class=mut style='margin-top:6px'>Band widths are "
             "logarithmic; counts are exact. &#10005; marks the filter that "
             "killed the most designs at each gate.</div></div>")
    h.append("<table><tr><th>stage</th><th class=n>in</th>"
             "<th class=n>out</th><th class=n>killed</th>"
             "<th class=n>% of input</th><th>shape</th></tr>")
    h.append(f"<tr><td>input</td><td class=n></td><td class=n>{n0}</td>"
             f"<td class=n></td><td class=n>100.00</td>"
             f"<td><div class=barwrap><div class=bar style='width:100%'>"
             f"</div></div></td></tr>")
    for rep in res.stage_reports:
        pc = 100.0 * rep["n_out"] / n0
        h.append(f"<tr><td>{e(rep['stage'])}</td><td class=n>{rep['n_in']}</td>"
                 f"<td class=n>{rep['n_out']}</td>"
                 f"<td class=n>{rep['n_killed']}</td>"
                 f"<td class=n>{pc:.2f}</td>"
                 f"<td><div class=barwrap><div class=bar "
                 f"style='width:{max(pc,0.4):.2f}%'></div></div></td></tr>")
    h.append("</table>")

    # attribution
    h.append("<h2>What killed each stage</h2>"
             "<div class=sub><b>killed</b> = this was the first failing "
             "filter &middot; <b>alone</b> = would reject on its own. "
             "A big <i>alone</i> with a small <i>killed</i> means the filter "
             "is redundant.</div>")
    for rep in res.stage_reports:
        h.append(f"<div class=card><b>{e(rep['stage'])}</b> "
                 f"<span class=mut>{rep['n_in']} &rarr; {rep['n_out']} "
                 f"({rep['seconds']:.1f}s)</span><br>"
                 f"<span class=mut>{e(rep.get('description',''))}</span>")
        if rep["filters"]:
            h.append("<table><tr><th>filter</th><th class=n>killed</th>"
                     "<th class=n>alone</th><th>why this threshold</th></tr>")
            rat = {f["label"]: f["rationale"] for f in rep["filters"]}
            for lab, k in sorted(rep["killed_by_filter"].items(),
                                 key=lambda kv: -kv[1]):
                a = rep["would_kill_alone"].get(lab, 0)
                h.append(f"<tr><td><code>{e(lab)}</code></td>"
                         f"<td class=n>{k}</td><td class=n>{a}</td>"
                         f"<td class=mut>{e(rat.get(lab,''))}</td></tr>")
            h.append("</table>")
        if rep.get("n_capped"):
            h.append(f"<div class=mut>rank cap removed {rep['n_capped']} "
                     f"({e(str(rep.get('cap')))})</div>")
        h.append("</div>")

    if p.get("cost_cap_note"):
        h.append(f"<div class=card class=mut>{e(p['cost_cap_note'])}</div>")

    # survivors
    h.append(f"<h2>Final panel ({len(res.survivors)})</h2>")
    for i, r in enumerate(res.survivors, 1):
        tag = ("<span class=tag>predicted</span>" if r.get(
            "is_structure_prediction") else
            "<span class='tag proxy'>proxy</span>")
        h.append(f"<div class=card><b>{i}. {e(r['design_id'])}</b> "
                 f"<span class=mut>{r.get('n_helices')}-helix, "
                 f"{r.get('length')} aa</span>{tag}"
                 f"<div class=seq>{e(r['sequence'])}</div>"
                 f"<span class=mut>dSASA</span> "
                 f"{_fmt(r.get('dsasa_total'),0)} &Aring;&sup2; &middot; "
                 f"<span class=mut>ddg_proxy</span> "
                 f"{_fmt(r.get('ddg_proxy'))} &middot; "
                 f"<span class=mut>hotspot cov</span> "
                 f"{_fmt(r.get('hotspot_coverage'))} &middot; "
                 f"<span class=mut>contacts</span> "
                 f"{_fmt(r.get('n_contacts'),0)} &middot; "
                 f"<span class=mut>MPNN nll</span> "
                 f"{_fmt(r.get('mpnn_nll'),3)}")
        if r.get("is_structure_prediction"):
            h.append(f"<br><span class=mut>pLDDT</span> "
                     f"{_fmt(r.get('plddt'),1)} &middot; "
                     f"<span class=mut>scRMSD</span> "
                     f"{_fmt(r.get('scrmsd'))} &Aring;")
        else:
            h.append(f"<br><span class=mut>helix propensity</span> "
                     f"{_fmt(r.get('helix_propensity'))} &middot; "
                     f"<span class=mut>monomer nll</span> "
                     f"{_fmt(r.get('monomer_nll'),3)} &middot; "
                     f"<span class=mut>triage confidence</span> "
                     f"{_fmt(r.get('fold_confidence_proxy'))}")
        h.append("</div>")

    h.append("<h2>What these numbers are and are not</h2><ul>")
    for c in _caveats(p):
        h.append(f"<li>{e(c)}</li>")
    h.append("</ul>")

    t = res.timings
    h.append(f"<div class=sub>gen+dock {t.get('generate_dock',0):.1f}s "
             f"&middot; design {t.get('design',0):.1f}s &middot; refold "
             f"{t.get('refold',0):.1f}s &middot; total "
             f"{t.get('total',0):.1f}s</div>")

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(h))
    return path
