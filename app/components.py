"""Look of the demo: design tokens, CSS and small HTML components.

Everything here is original: the palette and type are chosen to feel like the game's
menus (bone text on soot, thin rules, gold corner marks), the icons are simple line
drawings. No game art is used. Components are pure functions that return HTML strings,
so they are easy to test; every text from the data is escaped.
"""

from __future__ import annotations

from html import escape
from urllib.parse import quote

# ------------------------------------------------------------------ tokens ---

DAMAGE_COLORS = {
    "physical": "#b9b09f",
    "strike": "#b9b09f",
    "slash": "#b9b09f",
    "thrust": "#b9b09f",
    "magic": "#86a3db",
    "fire": "#d9823f",
    "lightning": "#e3cd6e",
    "dark": "#9a7fb3",
    "bleed": "#b54a40",
    "poison": "#93a352",
    "frost": "#a3cbd9",
    "curse": "#7c7a74",
}
# The damage an infusion adds, for the color of its chip.
INFUSION_KIND = {
    "fire": "fire", "chaos": "fire", "crystal": "magic", "simple": "magic",
    "lightning": "lightning", "deep": "dark", "dark": "dark", "blood": "bleed",
    "poison": "poison",
}  # fmt: skip

CSS = """
<style>
:root {
  --bg: #0b0a08; --panel: #13110e; --panel-2: #181510; --line: #2f2a22;
  --line-strong: #4a4236; --text: #ddd5c3; --muted: #968c7a; --faint: #5d564a;
  --gold: #c4a66c; --ember: #d9823f; --blood: #b54a40;
  --serif: "EB Garamond", Garamond, Georgia, serif;
  --caps: "Cinzel", "Trajan Pro", Georgia, serif;
}
/* Streamlit chrome */
.stApp { background:
  radial-gradient(1200px 500px at 50% -200px, rgba(217,130,63,0.07), transparent 70%),
  var(--bg); }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding: 2.2rem 2.4rem 3rem; max-width: 1180px; }
[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
.stTabs [role="tablist"] { gap: 24px; border-bottom: 1px solid var(--line); }
.stTabs [data-testid="stTab"] p { font-family: var(--caps); letter-spacing: .1em;
  font-size: 13px; text-transform: uppercase; color: var(--muted); white-space: nowrap; }
.stTabs [data-testid="stTab"][aria-selected="true"] p { color: var(--text); }
.stTabs [data-testid="stTab"]:hover p { color: var(--gold); }
[data-testid="stWidgetLabel"] p { font-family: var(--caps); font-size: 12px;
  letter-spacing: .1em; color: var(--muted); text-transform: uppercase; }
[data-testid="stExpander"] details { border: 1px solid var(--line); border-radius: 2px; }
[data-testid="stExpander"] summary p { font-family: var(--caps); letter-spacing: .08em; }

/* Text */
.dsa-overline, .dsa-label { font-family: var(--caps); text-transform: uppercase;
  letter-spacing: .16em; font-size: 12px; color: var(--gold); }
.dsa-title { font-family: var(--caps); font-weight: 500; font-size: 42px;
  letter-spacing: .06em; color: var(--text); margin: 2px 0 6px; line-height: 1.1; }
.dsa-sub { font-family: var(--serif); font-style: italic; color: var(--muted);
  font-size: 18px; margin: 0; }
.dsa-sub a { color: var(--gold); }
.dsa-note { font-family: var(--serif); color: var(--muted); font-size: 16px;
  margin: 4px 0 14px; line-height: 1.45; }
.dsa-section { display: flex; align-items: center; gap: 14px; margin: 26px 0 12px; }
.dsa-section::after { content: ""; flex: 1; height: 1px;
  background: linear-gradient(90deg, var(--line-strong), transparent); }
.dsa-divider { position: relative; height: 14px; margin: 16px 0 10px; }
.dsa-divider::before { content: ""; position: absolute; left: 0; right: 0; top: 50%;
  height: 1px; background: linear-gradient(90deg, transparent, var(--line-strong) 12%,
  var(--line-strong) 47%, transparent 47.5%, transparent 52.5%, var(--line-strong) 53%,
  var(--line-strong) 88%, transparent); }
.dsa-divider span { position: absolute; left: 50%; top: 50%; width: 8px; height: 8px;
  border: 1px solid var(--gold); transform: translate(-50%, -50%) rotate(45deg); }
.dsa-ico { display: inline-block; vertical-align: middle; background-color: currentColor;
  -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat; -webkit-mask-size: 100% 100%;
  mask-size: 100% 100%; }
.dsa-num { font-variant-numeric: tabular-nums lining-nums; }

/* Panels with gold corner marks */
.dsa-panel { position: relative; background: linear-gradient(180deg, var(--panel-2),
  var(--panel)); border: 1px solid var(--line); padding: 16px 18px; }
.dsa-panel::before, .dsa-panel::after { content: ""; position: absolute; width: 10px;
  height: 10px; border-color: var(--gold); border-style: solid; opacity: .7; }
.dsa-panel::before { top: -1px; left: -1px; border-width: 1px 0 0 1px; }
.dsa-panel::after { bottom: -1px; right: -1px; border-width: 0 1px 1px 0; }

/* Bars */
.dsa-bar { position: relative; height: 4px; background: var(--line); flex: 1; }
.dsa-bar > span { position: absolute; inset: 0 auto 0 0; background: var(--ember); }
.dsa-bar.gold > span { background: var(--gold); }

/* Chips */
.dsa-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.dsa-chip { display: inline-flex; align-items: center; gap: 6px; border: 1px solid
  var(--line); padding: 0 7px 1px; font-family: var(--serif); font-size: 14.5px;
  color: var(--text); white-space: nowrap; }
.dsa-chip i { width: 7px; height: 7px; transform: rotate(45deg); display: inline-block; }
.dsa-chip em { color: var(--muted); font-style: normal; }

/* Ranked weapons */
.dsa-table { width: 100%; border-collapse: collapse; font-family: var(--serif); }
.dsa-table th { font-family: var(--caps); font-weight: 400; font-size: 11px;
  letter-spacing: .14em; color: var(--muted); text-transform: uppercase; text-align: left;
  padding: 0 10px 8px; border-bottom: 1px solid var(--line-strong); }
.dsa-table td { padding: 11px 10px; border-bottom: 1px solid var(--line);
  vertical-align: middle; }
.dsa-table tr:hover td { background: rgba(196,166,108,0.04); }
.dsa-rank { font-family: var(--caps); color: var(--faint); font-size: 15px; width: 34px; }
.dsa-name { font-size: 19px; color: var(--text); line-height: 1.2; }
.dsa-type { font-size: 14px; color: var(--muted); }
.dsa-match { display: flex; align-items: center; gap: 10px; min-width: 150px; }
.dsa-match b { font-weight: 400; color: var(--text); width: 46px; text-align: right; }
.dsa-ok { color: var(--muted); }
.dsa-needs { color: var(--blood); }

/* Equipment screen */
.dsa-equipment { display: grid; gap: 22px;
  grid-template-columns: repeat(auto-fit, minmax(270px, 1fr)); }
.dsa-column { display: flex; flex-direction: column; gap: 8px; }
.dsa-slot { display: grid; grid-template-columns: 44px 1fr; gap: 12px; align-items: start;
  padding: 10px 12px; border: 1px solid var(--line); background: var(--panel); }
.dsa-slot.locked { border-color: rgba(196,166,108,0.55); }
.dsa-icon { width: 44px; height: 44px; border: 1px solid var(--line-strong);
  display: grid; place-items: center; color: var(--muted);
  background: radial-gradient(circle at 50% 40%, #1e1a14, #0f0d0a); }
.dsa-slot.empty .dsa-icon { color: var(--faint); border-color: var(--line); }
.dsa-slot .dsa-label { font-size: 10.5px; color: var(--muted); display: flex; gap: 6px;
  align-items: center; }
.dsa-slot .dsa-label .kept { color: var(--gold); }
.dsa-slot .dsa-name { font-size: 18px; margin: 1px 0 2px; }
.dsa-slot.empty .dsa-name { color: var(--faint); font-style: italic; }
.dsa-meta { font-size: 14px; color: var(--muted); }
.dsa-conf { display: flex; align-items: center; gap: 8px; margin-top: 6px; }
.dsa-conf b { font-weight: 400; font-size: 13px; color: var(--muted); width: 34px; }
.dsa-alts { font-size: 13.5px; color: var(--faint); margin-top: 4px; }
.dsa-spells { display: grid; gap: 8px;
  grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); }

/* Summary strip */
.dsa-stats { display: grid; gap: 14px;
  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); margin: 6px 0 4px; }
.dsa-stat .dsa-label { color: var(--muted); }
.dsa-stat .value { font-family: var(--serif); font-size: 26px; color: var(--text);
  margin: 2px 0 8px; }
.dsa-stat .value small { font-size: 16px; color: var(--muted); margin-left: 6px; }
.dsa-load { position: relative; height: 6px; background: var(--line); margin-top: 4px; }
.dsa-load > span { position: absolute; inset: 0 auto 0 0; background: var(--ember); }
.dsa-load > u { position: absolute; top: -3px; bottom: -3px; width: 1px;
  background: var(--faint); }
.dsa-ticks { display: flex; justify-content: space-between; font-family: var(--serif);
  font-size: 12.5px; color: var(--faint); margin-top: 5px; }
.dsa-pips { display: flex; gap: 5px; flex-wrap: wrap; margin-top: 6px; }
.dsa-pips i { width: 12px; height: 12px; border: 1px solid var(--line-strong);
  transform: rotate(45deg); }
.dsa-pips i.on { background: var(--gold); border-color: var(--gold); }

/* Boss */
.dsa-boss h3 { font-family: var(--caps); font-weight: 500; letter-spacing: .06em;
  font-size: 22px; margin: 2px 0 12px; color: var(--text); }
.dsa-boss .rows { display: grid; grid-template-columns: 110px 1fr; gap: 8px 14px;
  align-items: center; }
.dsa-boss .rows > span { font-family: var(--caps); font-size: 11px; letter-spacing: .14em;
  color: var(--muted); text-transform: uppercase; }
.dsa-boss .src { font-size: 13.5px; color: var(--faint); margin-top: 12px; }
.dsa-boss .src a { color: var(--muted); }

/* Lists of neighbours */
.dsa-list { list-style: none; padding: 0; margin: 0; font-family: var(--serif); }
.dsa-list li { display: grid; grid-template-columns: 1fr 110px; gap: 12px;
  align-items: center; padding: 8px 0; border-bottom: 1px solid var(--line); }
.dsa-list .dsa-name { font-size: 17px; }
.dsa-list .dsa-type { font-size: 13.5px; }

@media (max-width: 640px) {
  .dsa-title { font-size: 32px; }
  .dsa-table .hide-sm { display: none; }
  .dsa-table td { padding: 10px 6px; }
  .dsa-match { min-width: 96px; gap: 8px; }
  .dsa-name { font-size: 17px; }
  .dsa-boss .rows { grid-template-columns: 1fr; gap: 4px; }
}
</style>
"""

# Simple original line icons (24x24, drawn with the current text color).
_ICON_PATHS = {
    "right": '<path d="M12 2.5l1.7 2.3V15h-3.4V4.8z"/><path d="M7.5 15h9"/>'
             '<path d="M12 15v4.2"/><circle cx="12" cy="20.5" r="1.2"/>',
    "left": '<path d="M12 3l7 2.6v5.3c0 4.4-2.9 7.6-7 10.1-4.1-2.5-7-5.7-7-10.1V5.6z"/>'
            '<path d="M12 6.5v11"/><path d="M8.5 10h7"/>',
    "head": '<path d="M5.5 14a6.5 6.5 0 0 1 13 0v5h-13z"/><path d="M8 13.5h8"/>'
            '<path d="M12 13.5V19"/><path d="M12 4v3.5"/>',
    "body": '<path d="M7.5 4.5l2.3 1.7h4.4l2.3-1.7 3 2.8-2 3V20h-11V10.3l-2-3z"/>'
            '<path d="M12 6.5V20"/><path d="M8.5 13h7"/>',
    "arms": '<path d="M8.5 21v-6.5L6.4 11V6.5h1.8v3.8h.9V4.5h1.8v5.8h.9V4h1.8v6.3h.9V5h1.8'
            'v6.6l-1.9 2.9V21z"/>',
    "legs": '<path d="M9 3h5.2v9.5l4.3 4.2V20H8.4v-3.4l.9-3.6z"/><path d="M9.2 9h5"/>',
    "ring": '<circle cx="12" cy="14.5" r="5.8"/><path d="M9.8 7l2.2-3.5L14.2 7z"/>',
    "spell": '<path d="M12 3c.6 3.8 5 5.4 5 10.2a5 5 0 0 1-10 0c0-2.9 1.6-4.2 2-6.6 1.4 1 1.9 2.2'
             ' 2 3.4 1.2-1.3 1.3-4.1 1-7z"/>',
    "lock": '<rect x="6.5" y="11" width="11" height="8.5"/><path d="M9 11V8.2a3 3 0 0 1 6 0V11"/>',
}  # fmt: skip
SLOT_ICONS = {"right1": "right", "right2": "right", "left1": "left", "left2": "left",
              "head": "head", "body": "body", "arms": "arms", "legs": "legs",
              "ring": "ring", "spell": "spell"}  # fmt: skip


def _icon_css() -> str:
    """Streamlit's HTML sanitizer removes inline <svg>, so each icon is a CSS mask (a
    data URI) painted with the current text color."""
    rules = []
    for name, paths in _ICON_PATHS.items():
        svg = (
            "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' "
            f"stroke='black' stroke-width='1.3' stroke-linejoin='round'>{paths}</svg>"
        )
        uri = "data:image/svg+xml," + quote(svg)
        rules.append(f'.dsa-ico-{name} {{ -webkit-mask-image: url("{uri}"); '
                     f'mask-image: url("{uri}"); }}')  # fmt: skip
    return "\n".join(rules)


CSS = CSS.replace("</style>", _icon_css() + "\n</style>")


def icon(name: str, size: int = 24) -> str:
    return (f'<span class="dsa-ico dsa-ico-{name}" role="img" aria-hidden="true" '
            f'style="width:{size}px;height:{size}px"></span>')  # fmt: skip


def divider() -> str:
    """A thin rule with a small diamond in the middle (original ornament)."""
    return '<div class="dsa-divider" aria-hidden="true"><span></span></div>'


# ------------------------------------------------------------------ pieces ---


def header(title: str, subtitle_html: str) -> str:
    return (f'<div class="dsa-overline">Dark Souls III</div><h1 class="dsa-title">'
            f'{escape(title)}</h1><p class="dsa-sub">{subtitle_html}</p>{divider()}')  # fmt: skip


def section(title: str) -> str:
    return f'<div class="dsa-section"><span class="dsa-label">{escape(title)}</span></div>'


def note(text: str) -> str:
    return f'<p class="dsa-note">{escape(text)}</p>'


def chip(label: str, kind: str | None = None, extra: str | None = None) -> str:
    color = DAMAGE_COLORS.get(kind or "", "transparent")
    dot = f'<i style="background:{color}"></i>' if kind else ""
    tail = f" <em>{escape(extra)}</em>" if extra else ""
    return f'<span class="dsa-chip">{dot}{escape(label)}{tail}</span>'


def damage_chips(kinds: list[str]) -> str:
    return '<span class="dsa-chips">' + "".join(chip(k, k) for k in kinds) + "</span>"


def bar(share: float, gold: bool = False) -> str:
    width = max(0.0, min(1.0, share)) * 100
    kind = "dsa-bar gold" if gold else "dsa-bar"
    return f'<span class="{kind}"><span style="width:{width:.1f}%"></span></span>'


def weapon_table(rows: list[dict]) -> str:
    """Ranked weapons. Each row: name, type, score (0-1), top (score of the first row),
    missing ({stat: points}), infusions ([(name, probability)])."""
    body = []
    for rank, row in enumerate(rows, start=1):
        if row["missing"]:
            needs = ", ".join(f"{s[:3].title()} +{v}" for s, v in row["missing"].items())
            requirement = f'<span class="dsa-needs">needs {escape(needs)}</span>'
        else:
            requirement = '<span class="dsa-ok">wieldable</span>'
        infusions = (
            "".join(
                chip(name.title(), INFUSION_KIND.get(name, "physical"), f"{p:.0%}")
                for name, p in row["infusions"]
            )
            or '<span class="dsa-ok">not infusable</span>'
        )
        share = row["score"] / row["top"] if row["top"] else 0
        body.append(
            f'<tr data-weapon="{escape(row["name"])}">'
            f'<td class="dsa-rank">{rank}</td>'
            f'<td><div class="dsa-name">{escape(row["name"])}</div>'
            f'<div class="dsa-type">{escape(row["type"])} · {requirement}</div></td>'
            f'<td><div class="dsa-match">{bar(share)}<b class="dsa-num">{row["score"]:.1%}</b>'
            f"</div></td>"
            f'<td class="hide-sm"><span class="dsa-chips">{infusions}</span></td></tr>'
        )  # fmt: skip
    head = ('<tr><th></th><th>Weapon</th><th>Match</th>'
            '<th class="hide-sm">Infusions players pick</th></tr>')  # fmt: skip
    return f'<table class="dsa-table"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table>'


def slot_tile(slot: str, label: str, name: str | None, detail: str, probability: float,
              locked: bool, alternatives: list[str]) -> str:  # fmt: skip
    classes = "dsa-slot" + (" empty" if not name else "") + (" locked" if locked else "")
    kept = f'<span class="kept">{icon("lock", 12)} kept</span>' if locked else ""
    shown = escape(name) if name else "Empty"
    meta = f'<div class="dsa-meta">{escape(detail)}</div>' if detail else ""
    if locked:
        confidence = ""
    elif not name:
        confidence = f'<div class="dsa-meta">left empty by the model ({probability:.0%})</div>'
    else:
        confidence = (f'<div class="dsa-conf">{bar(probability, gold=True)}'
                      f'<b class="dsa-num">{probability:.0%}</b></div>')  # fmt: skip
    alts = (f'<div class="dsa-alts">or {escape(", ".join(alternatives))}</div>'
            if alternatives else "")  # fmt: skip
    return (
        f'<div class="{classes}" data-slot="{slot}" data-item="{escape(name or "")}" '
        f'data-locked="{str(locked).lower()}">'
        f'<div class="dsa-icon">{icon(SLOT_ICONS[slot])}</div>'
        f'<div><div class="dsa-label">{escape(label)} {kept}</div>'
        f'<div class="dsa-name">{shown}</div>{meta}{confidence}{alts}</div></div>'
    )


def burden_stat(burden: float, weight: float, load: float) -> str:
    """Equip load with the game's roll thresholds (30%, 70%, 100%)."""
    if burden < 0.3:
        roll = "light roll"
    elif burden < 0.7:
        roll = "medium roll"
    elif burden <= 1.0:
        roll = "heavy roll"
    else:
        roll = "overloaded"
    fill = min(burden, 1.0) * 100
    ticks = "".join(f'<u style="left:{t}%"></u>' for t in (30, 70))
    return (
        '<div class="dsa-stat dsa-panel"><div class="dsa-label">Equip load</div>'
        f'<div class="value dsa-num">{burden:.0%}'
        f"<small>{weight:.1f} / {load:.1f} · {roll}</small></div>"
        f'<div class="dsa-load"><span style="width:{fill:.1f}%"></span>{ticks}</div>'
        '<div class="dsa-ticks"><span>0</span><span>30%</span><span>70%</span><span>100%</span>'
        "</div></div>"
    )  # fmt: skip


def attunement_stat(used: int, total: int) -> str:
    pips = "".join(f'<i class="{"on" if i < used else ""}"></i>' for i in range(max(total, 0)))
    if not total:
        pips = '<span class="dsa-ok">No attunement slot at this attunement</span>'
    return ('<div class="dsa-stat dsa-panel"><div class="dsa-label">Attunement slots</div>'
            f'<div class="value dsa-num">{used} <small>of {total} used</small></div>'
            f'<div class="dsa-pips">{pips}</div></div>')  # fmt: skip


def boss_panel(boss) -> str:
    """The boss summary (serving.BossSummary)."""
    rows = [("Deals", damage_chips(boss.deals))]
    for label, kinds in (("Weak to", boss.weak_to), ("Resists", boss.resistant_to),
                         ("Immune to", boss.immune_to)):  # fmt: skip
        if kinds:
            rows.append((label, damage_chips(kinds)))
    grid = "".join(f"<span>{label}</span><div>{chips}</div>" for label, chips in rows)
    return (
        f'<div class="dsa-panel dsa-boss" data-boss="{escape(boss.name)}">'
        f'<div class="dsa-label">Preparing for</div><h3>{escape(boss.name)}</h3>'
        f'<div class="rows">{grid}</div>'
        f'<div class="src">Boss data: <a href="{escape(boss.page)}" target="_blank">'
        "Dark Souls Wiki</a>, CC BY-SA 3.0</div></div>"
    )


def neighbour_list(items: list[dict]) -> str:
    rows = "".join(
        f'<li data-weapon="{escape(i["name"])}"><div><div class="dsa-name">{escape(i["name"])}'
        f'</div><div class="dsa-type">{escape(i["weapon_type"])}</div></div>'
        f'<div class="dsa-match">{bar(i["similarity"], gold=True)}'
        f'<b class="dsa-num">{i["similarity"]:.2f}</b></div></li>'
        for i in items
    )  # fmt: skip
    return f'<ul class="dsa-list">{rows}</ul>'
