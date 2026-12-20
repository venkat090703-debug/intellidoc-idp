"""Home - the command deck: graphite / black, only module buttons."""

from __future__ import annotations

import streamlit as st

from ui import art
from ui.components import render
from ui.theme import PALETTES, apply_theme

apply_theme("home")

MODULES = [  # key, page file, code, name, description, icon
    ("scan", "views/scan.py", "MOD-01", "Scan Lab",
     "Upload PDFs & images · OCR · extract & validate fields", "scan"),
    ("vault", "views/vault.py", "MOD-02", "Data Vault",
     "Archive of scanned documents · review & correct", "vault"),
    ("insights", "views/insights.py", "MOD-03", "Insights",
     "Live analytics · accuracy · processing telemetry", "insights"),
    ("codex", "views/codex.py", "MOD-04", "Codex",
     "What IntelliDoc is & how the pipeline works", "codex"),
]

HOME_CSS = """
/* ---------- animated backdrop ---------- */
.fx{position:fixed;inset:0;pointer-events:none;z-index:-1;overflow:hidden;}
.fx-floor{position:absolute;left:-50%;right:-50%;bottom:-8vh;height:58vh;
  background-image:linear-gradient(rgba(220,226,232,.20) 1px,transparent 1px),
  linear-gradient(90deg,rgba(220,226,232,.20) 1px,transparent 1px);
  background-size:64px 64px;transform:perspective(520px) rotateX(64deg);
  transform-origin:50% 100%;animation:floor 7s linear infinite;
  -webkit-mask-image:linear-gradient(to top,#000 10%,transparent 85%);
  mask-image:linear-gradient(to top,#000 10%,transparent 85%);}
.fx-ring{position:absolute;left:50%;top:44%;width:min(86vw,780px);
  aspect-ratio:1;transform:translate(-50%,-50%);opacity:.22;
  background:%RING% center/contain no-repeat;animation:spinr 80s linear
  infinite;}
.fx-ring.r2{width:min(60vw,520px);opacity:.16;animation-duration:50s;
  animation-direction:reverse;}
.fx-doc{position:absolute;width:min(24vw,280px);aspect-ratio:280/340;
  opacity:.22;background:%DOC% center/contain no-repeat;}
.fx-doc.l{left:3vw;top:22vh;transform:perspective(700px) rotateY(28deg)
  rotateZ(-6deg);}
.fx-doc.r{right:3vw;top:30vh;transform:perspective(700px) rotateY(-28deg)
  rotateZ(6deg);}
.fx-beam{position:absolute;left:0;right:0;height:2px;top:12%;
  background:linear-gradient(90deg,transparent,rgba(255,255,255,.85),
  transparent);box-shadow:0 0 18px 4px rgba(230,235,240,.35);
  animation:beam 6.5s ease-in-out infinite alternate;}
.fx-scanlines{position:absolute;inset:0;background:repeating-linear-gradient(
  0deg,rgba(255,255,255,.025) 0 1px,transparent 1px 3px);}
.fx-hud{position:absolute;font-family:'JetBrains Mono',monospace;
  font-size:.62rem;letter-spacing:.22em;color:rgba(210,216,222,.45);
  text-transform:uppercase;line-height:1.7;}
.fx-hud.tl{left:1.4rem;top:3.6rem;} .fx-hud.tr{right:1.4rem;top:3.6rem;
  text-align:right;} .fx-hud.bl{left:1.4rem;bottom:1.2rem;}
.fx-hud.br{right:1.4rem;bottom:1.2rem;text-align:right;}
.fx-dot{position:absolute;width:3px;height:3px;background:#e9edf1;
  box-shadow:0 0 8px #fff;opacity:.5;animation:drift 9s ease-in-out infinite;}

/* ---------- hero ---------- */
.hero{text-align:center;padding:1.2rem 0 .6rem;position:relative;}
.hero-emblem{width:96px;height:96px;margin:0 auto .6rem;
  filter:drop-shadow(0 0 14px rgba(255,255,255,.35));
  animation:float 5s ease-in-out infinite;}
.hero-emblem .svgi{width:100% !important;height:100% !important;}
.hero-kicker{font-family:'JetBrains Mono',monospace;font-size:.7rem;
  letter-spacing:.42em;color:#9aa3ad;text-transform:uppercase;}
.glitch{position:relative;display:inline-block;font-family:'Orbitron',
  sans-serif;font-weight:900;font-size:clamp(2.5rem,9vw,5.6rem);
  letter-spacing:.16em;line-height:1.05;margin:.35rem 0 .4rem;
  padding-left:.16em;background:linear-gradient(180deg,#ffffff 0%,#d9dee3 45%,
  #7f8891 100%);-webkit-background-clip:text;background-clip:text;
  color:transparent;filter:drop-shadow(0 0 22px rgba(255,255,255,.18));}
.glitch::before,.glitch::after{content:attr(data-text);position:absolute;
  left:0;top:0;width:100%;padding-left:.16em;background:inherit;
  -webkit-background-clip:text;background-clip:text;color:transparent;}
.glitch::before{transform:translate(3px,0);opacity:.55;
  clip-path:inset(0 0 62% 0);animation:gl1 3.2s steps(1) infinite;}
.glitch::after{transform:translate(-3px,0);opacity:.55;
  clip-path:inset(58% 0 0 0);animation:gl2 2.7s steps(1) infinite;}
.hero-sub{color:#b4bcc5;font-size:clamp(.95rem,2.4vw,1.1rem);max-width:620px;
  margin:0 auto;}
.hero-rule{display:flex;justify-content:center;gap:.9rem;margin:1.1rem 0 0;
  font-family:'JetBrains Mono',monospace;font-size:.62rem;letter-spacing:.3em;
  color:#7f8891;flex-wrap:wrap;}
.hero-rule b{color:#e9edf1;font-weight:400;}

/* ---------- module cards ---------- */
[class*="st-key-card_"]{position:relative;}
[class*="st-key-go_"]{position:absolute !important;inset:0;z-index:5;
  margin:0 !important;}
[class*="st-key-go_"] .stButton,[class*="st-key-go_"] button{
  position:absolute !important;inset:0;width:100% !important;
  height:100% !important;opacity:0 !important;cursor:pointer;
  clip-path:none !important;}
.mcard{position:relative;min-height:232px;padding:1.5rem 1.5rem 1.3rem;
  display:flex;flex-direction:column;gap:.55rem;overflow:hidden;
  background:linear-gradient(150deg,rgba(32,35,40,.86),rgba(8,9,11,.92));
  border:1px solid rgba(220,226,232,.16);
  transition:transform .25s,border-color .25s,box-shadow .25s;}
.mcard::after{content:"";position:absolute;inset:0;background:radial-gradient(
  circle at 85% 15%,rgba(var(--c-rgb),.20),transparent 55%);opacity:.55;
  transition:opacity .25s;pointer-events:none;}
[class*="st-key-card_"]:hover .mcard{transform:translateY(-4px);
  border-color:rgba(var(--c-rgb),.8);box-shadow:0 0 0 1px rgba(var(--c-rgb),
  .35),
  0 18px 50px rgba(0,0,0,.55),0 0 40px rgba(var(--c-rgb),.25);}
[class*="st-key-card_"]:hover .mcard::after{opacity:1;}
.mcard .brk{position:absolute;width:16px;height:16px;border-color:var(--c);
  border-style:solid;border-width:0;opacity:.9;}
.brk.tl{left:8px;top:8px;border-top-width:2px;border-left-width:2px;}
.brk.tr{right:8px;top:8px;border-top-width:2px;border-right-width:2px;}
.brk.bl{left:8px;bottom:8px;border-bottom-width:2px;border-left-width:2px;}
.brk.br{right:8px;bottom:8px;border-bottom-width:2px;border-right-width:2px;}
.mtop{display:flex;justify-content:space-between;align-items:center;
  font-family:'JetBrains Mono',monospace;font-size:.62rem;letter-spacing:.22em;
  color:#8f98a2;}
.mstat{display:flex;align-items:center;gap:.4rem;color:var(--c);}
.mstat i{width:6px;height:6px;background:var(--c);box-shadow:0 0 8px var(--c);
  animation:blink 1.4s steps(2) infinite;}
.mico{width:52px;height:52px;display:grid;place-items:center;
  border:1px solid rgba(var(--c-rgb),.5);background:rgba(var(--c-rgb),.08);
  color:var(--c);clip-path:polygon(25% 0,75% 0,100% 50%,75% 100%,25% 100%,
  0 50%);margin-top:.3rem;}
.mname{font-family:'Orbitron',sans-serif;font-weight:700;font-size:1.3rem;
  letter-spacing:.14em;text-transform:uppercase;color:#f3f6f9;}
.mdesc{color:#a7b0ba;font-size:.92rem;line-height:1.45;flex:1;}
.mgo{display:flex;align-items:center;justify-content:space-between;
  font-family:'Orbitron',sans-serif;font-size:.66rem;letter-spacing:.24em;
  color:var(--c);border-top:1px solid rgba(220,226,232,.12);padding-top:.7rem;}
.mgo b{transition:transform .25s;}
[class*="st-key-card_"]:hover .mgo b{transform:translateX(6px);}
.msweep{position:absolute;left:0;right:0;top:0;height:2px;background:
  linear-gradient(90deg,transparent,var(--c),transparent);opacity:0;}
[class*="st-key-card_"]:hover .msweep{opacity:1;animation:cardscan 1.6s
  ease-in-out infinite;}

@keyframes floor{to{background-position:0 64px,0 0}}
@keyframes spinr{to{transform:translate(-50%,-50%) rotate(360deg)}}
@keyframes beam{0%{top:10%}100%{top:88%}}
@keyframes float{50%{transform:translateY(-6px)}}
@keyframes drift{50%{transform:translate(14px,-22px);opacity:.15}}
@keyframes cardscan{0%{top:0}100%{top:100%}}
@keyframes gl1{0%,86%{transform:translate(0,0)}88%{transform:translate(4px,
  -1px)}92%{transform:translate(-3px,1px)}96%{transform:translate(2px,0)}}
@keyframes gl2{0%,80%{transform:translate(0,0)}83%{transform:translate(-4px,
  1px)}88%{transform:translate(3px,-1px)}93%{transform:translate(-2px,0)}}

@media (max-width:700px){
  .fx-doc{display:none;}
  .fx-hud{font-size:.5rem;letter-spacing:.16em;}
  .fx-hud.tl,.fx-hud.tr{top:3rem;}
  .fx-hud.bl,.fx-hud.br{display:none;}
  .hero-emblem{width:76px;height:76px;}
  .mcard{min-height:200px;padding:1.25rem;}
  .mname{font-size:1.1rem;}
}
@media (prefers-reduced-motion:reduce){
  .fx-floor,.fx-ring,.fx-beam,.fx-dot,.glitch::before,.glitch::after,
  .hero-emblem{animation:none !important;}
}
"""

DOTS = [(12, 18), (22, 64), (35, 30), (48, 78), (63, 22), (72, 58),
        (84, 36), (91, 72), (8, 84), (56, 48)]


def backdrop() -> tuple[str, str]:
    """CSS and markup of the fixed animated layers behind the content."""
    ring = art.data_uri(art.radar_rings("rgba(230,235,240,0.9)"))
    doc = art.data_uri(art.floor_doc("rgba(230,235,240,0.9)"))
    css = HOME_CSS.replace("%RING%", ring).replace("%DOC%", doc)
    dots = "".join(
        f'<span class="fx-dot" style="left:{x}%;top:{y}%;'
        f'animation-delay:-{i * 0.9:.1f}s"></span>'
        for i, (x, y) in enumerate(DOTS))
    return f"<style>{css}</style>", ("<div class='fx'>"
            "<div class='fx-floor'></div><div class='fx-ring'></div>"
            "<div class='fx-ring r2'></div><div class='fx-doc l'></div>"
            "<div class='fx-doc r'></div><div class='fx-beam'></div>"
            f"{dots}<div class='fx-scanlines'></div>"
            "<div class='fx-hud tl'>◤ INTELLIDOC/OS v1.0<br>NODE 0x1F·A3</div>"
            "<div class='fx-hud tr'>SCANNER ARMED ◥<br>4 MODULES ONLINE</div>"
            "<div class='fx-hud bl'>◣ OCR · NER · VALIDATION</div>"
            "<div class='fx-hud br'>SECURE LOCAL CHANNEL ◢</div></div>")


def hero() -> str:
    """Emblem, glitch title and tagline."""
    return (f"<div class='hero'><div class='hero-emblem'>{art.emblem()}</div>"
            "<div class='hero-kicker'>// Intelligent Document Processing</div>"
            "<div class='glitch' data-text='INTELLIDOC'>INTELLIDOC</div>"
            "<p class='hero-sub'>Neural OCR, entity extraction and validation "
            "— turn any scanned document into clean, verified data.</p>"
            "<div class='hero-rule'><span>◆ <b>OCR</b></span><span>◆ <b>NER"
            "</b></span><span>◆ <b>VALIDATION</b></span><span>◆ <b>VAULT</b>"
            "</span></div></div>")


def card(code: str, name: str, desc: str, icon_name: str, color: str,
         rgb: str) -> str:
    """Visual of a module button (the real button lies on top of it)."""
    return (f"<div class='mcard' style='--c:{color};--c-rgb:{rgb}'>"
            "<span class='brk tl'></span><span class='brk tr'></span>"
            "<span class='brk bl'></span><span class='brk br'></span>"
            "<div class='msweep'></div>"
            f"<div class='mtop'><span>{code}</span><span class='mstat'><i></i>"
            "ONLINE</span></div>"
            f"<div class='mico'>{art.icon(icon_name, color, 26)}</div>"
            f"<div class='mname'>{name}</div><div class='mdesc'>{desc}</div>"
            "<div class='mgo'><span>ENTER MODULE</span><b>→</b></div></div>")


style, layers = backdrop()
render(style)
render(layers)
render(hero())

for row in (MODULES[:2], MODULES[2:]):
    for col, (key, path, code, name, desc, ico) in zip(
            st.columns(2), row, strict=True):
        palette = PALETTES[key]
        with col, st.container(key=f"card_{key}"):
            render(card(code, name, desc, ico, palette.acc, palette.rgb))
            if st.button(f"Open {name}", key=f"go_{key}", width="stretch"):
                st.switch_page(path)
