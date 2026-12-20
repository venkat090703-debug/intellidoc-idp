"""Visual theme: one colour world per page plus shared HUD styling.

``apply_theme(page)`` injects the CSS for a page. Shared rules give every
page the same spacing rhythm (``--gap``), fonts and responsive behaviour;
the page palette and a page-specific block give each module its own
gradient, background art and panel shape:

* home      graphite / black, radar rings, perspective grid, scan beam
* scan      cyan / deep blue, scanned pages with OCR boxes, bracketed panels
* vault     violet / magenta, database stacks, hexagon lattice, glass panels
* insights  amber / orange, chart line-art, dashboard panels with top bar
* codex     emerald / lime, neural network + flow chart, terminal panels
"""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from ui import art


@dataclass(frozen=True)
class Palette:
    """Colours of one page."""

    acc: str        # main accent
    acc2: str       # secondary accent (gradients)
    rgb: str        # accent as "r,g,b" for rgba()
    bg: str         # page background gradient
    panel: str      # panel fill
    ink: str        # muted text


PALETTES: dict[str, Palette] = {
    "home": Palette("#dfe4ea", "#7d868f", "223,228,234",
                    "radial-gradient(ellipse 120% 80% at 50% -10%, #3a3f46 0%,"
                    " #1a1d21 42%, #0a0b0d 72%, #000 100%)",
                    "rgba(20,22,26,.72)", "#9aa3ad"),
    "scan": Palette("#00e5ff", "#2f7bff", "0,229,255",
                    "linear-gradient(160deg, #00040a 0%, #001526 40%,"
                    " #002a3d 75%, #003c52 100%)",
                    "rgba(0,18,30,.72)", "#8fb7c7"),
    "vault": Palette("#c77dff", "#ff4fd8", "199,125,255",
                     "linear-gradient(160deg, #05000b 0%, #170428 40%,"
                     " #2c0841 75%, #3d0b52 100%)",
                     "rgba(24,6,40,.68)", "#b9a3cf"),
    "insights": Palette("#ffb020", "#ff5e1a", "255,176,32",
                        "linear-gradient(160deg, #0a0400 0%, #211000 40%,"
                        " #3a1c00 75%, #4d2600 100%)",
                        "rgba(34,16,0,.70)", "#d0b48c"),
    "codex": Palette("#00ff9c", "#b7ff3c", "0,255,156",
                     "linear-gradient(160deg, #000805 0%, #001d13 40%,"
                     " #003222 75%, #00422d 100%)",
                     "rgba(0,26,17,.70)", "#93c9b0"),
}

STATUS_COLORS = {"ok": "#3dffa8", "verified": "#5ab8ff", "review": "#ffd166",
                 "missing": "#8b95a5", "invalid": "#ff5470"}


def _rgba(p: Palette, alpha: float) -> str:
    return f"rgba({p.rgb},{alpha})"


# ------------------------------------------------------------- base CSS ---
BASE_CSS = """
:root{
  --gap:1.25rem; --pad:1.35rem;
  --font-d:'Orbitron',sans-serif; --font-b:'Chakra Petch',sans-serif;
  --font-m:'JetBrains Mono',monospace;
  --acc:%ACC%; --acc2:%ACC2%; --acc-rgb:%RGB%; --panel:%PANEL%; --ink:%INK%;
}
html,body,.stApp{font-family:var(--font-b);}
.stApp{background:%BG% !important; background-attachment:fixed !important;
  color:#e6edf3;}
.stApp::before{content:"";position:fixed;inset:0;pointer-events:none;
  z-index:0;background:%ART%;}
.stApp::after{content:"";position:fixed;inset:0;pointer-events:none;
  z-index:0;background-image:%GRID%;background-size:44px 44px;
  opacity:.16;-webkit-mask-image:radial-gradient(ellipse at 50% 40%,
  #000 20%,transparent 75%);mask-image:radial-gradient(ellipse at 50% 40%,
  #000 20%,transparent 75%);}
[data-testid="stAppViewContainer"],[data-testid="stMain"]{
  background:transparent !important;}
[data-testid="stMain"]{position:relative;z-index:1;}
[data-testid="stHeader"]{background:transparent !important;}
[data-testid="stDecoration"],[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],[data-testid="stSidebarNav"]{
  display:none !important;}
[data-testid="stMainBlockContainer"]{max-width:1180px;
  padding:3.4rem 1.6rem 4.5rem !important;}
[data-testid="stVerticalBlock"]{gap:var(--gap) !important;}
[data-testid="stHorizontalBlock"]{gap:var(--gap) !important;
  row-gap:var(--gap) !important;}
h1,h2,h3,h4,h5{font-family:var(--font-d) !important;letter-spacing:.06em;}
p,li,label{font-family:var(--font-b);}
code{font-family:var(--font-m) !important;}
::selection{background:rgba(var(--acc-rgb),.35);}
::-webkit-scrollbar{width:8px;height:8px;}
::-webkit-scrollbar-thumb{background:rgba(var(--acc-rgb),.35);}
::-webkit-scrollbar-track{background:transparent;}

/* ---------- widgets ---------- */
[data-testid="stWidgetLabel"] p{font-family:var(--font-m) !important;
  font-size:.7rem !important;letter-spacing:.14em;text-transform:uppercase;
  color:var(--ink) !important;}
.stButton button,.stDownloadButton button,[data-testid="stPopover"]>div>button,
[data-testid="stPopoverButton"]{
  font-family:var(--font-d) !important;letter-spacing:.14em;
  text-transform:uppercase;font-size:.72rem;min-height:2.9rem;
  border:1px solid rgba(var(--acc-rgb),.55) !important;border-radius:2px;
  background:rgba(var(--acc-rgb),.06) !important;color:var(--acc) !important;
  clip-path:polygon(10px 0,100% 0,100% calc(100% - 10px),
    calc(100% - 10px) 100%,0 100%,0 10px);
  transition:background .2s,box-shadow .2s,color .2s;}
.stButton button p,.stDownloadButton button p,
  [data-testid="stPopover"] button p{
  font-family:inherit !important;font-size:inherit !important;
  letter-spacing:inherit;font-weight:600;}
.stButton button:hover,.stDownloadButton button:hover,
[data-testid="stPopover"] button:hover{
  background:rgba(var(--acc-rgb),.18) !important;color:#fff !important;
  box-shadow:0 0 22px rgba(var(--acc-rgb),.35);}
.stButton button[kind="primary"],button[data-testid="stBaseButton-primary"]{
  background:linear-gradient(90deg,var(--acc),var(--acc2)) !important;
  color:#03060a !important;border:none !important;}
.stButton button[kind="primary"]:hover{filter:brightness(1.15);
  color:#000 !important;}
.stButton button:disabled{opacity:.35;filter:grayscale(.6);}
[data-baseweb="select"]>div,[data-baseweb="input"],[data-baseweb="textarea"],
.stTextArea textarea,.stTextInput input{
  background:rgba(3,6,10,.7) !important;
  border-color:rgba(var(--acc-rgb),.28) !important;
  border-radius:2px !important;
  font-family:var(--font-m) !important;font-size:.82rem;}
[data-baseweb="tag"]{background:rgba(var(--acc-rgb),.18) !important;
  border-radius:2px !important;}
[data-baseweb="tag"] span{font-family:var(--font-m);color:#fff;}
[data-baseweb="popover"] li{font-family:var(--font-m);font-size:.8rem;}
[data-testid="stFileUploaderDropzone"]{
  background:repeating-linear-gradient(135deg,rgba(var(--acc-rgb),.05) 0 10px,
  transparent 10px 20px),rgba(3,6,10,.6) !important;
  border:1px dashed rgba(var(--acc-rgb),.55) !important;border-radius:2px;
  padding:1.3rem 1rem;}
[data-testid="stFileUploaderDropzoneInstructions"] span{
  font-family:var(--font-d);letter-spacing:.1em;font-size:.72rem;}
[data-testid="stFileUploaderDropzone"] button{min-height:2.4rem;}
[data-testid="stSlider"] [style*="translate(-50%"]>div:last-child,
[data-testid="stSlider"] [role="slider"]{background:var(--acc) !important;
  box-shadow:0 0 12px rgba(var(--acc-rgb),.8);}
[data-testid="stCheckbox"] label span,[data-testid="stToggle"] label span{
  font-family:var(--font-b);}
[data-testid="stProgress"] p{font-family:var(--font-m);font-size:.75rem;
  letter-spacing:.08em;color:var(--acc);}
[data-testid="stProgress"]>div>div>div>div{
  background:linear-gradient(90deg,var(--acc),var(--acc2)) !important;}
[data-testid="stExpander"] details{border:1px solid rgba(var(--acc-rgb),.3);
  border-radius:3px;background:var(--panel);backdrop-filter:blur(8px);}
[data-testid="stExpander"] summary{padding:.9rem 1.1rem;}
[data-testid="stExpander"] summary p{font-family:var(--font-d);
  letter-spacing:.08em;font-size:.82rem;}
[data-testid="stExpander"] summary:hover{background:rgba(var(--acc-rgb),.07);}
[data-testid="stExpanderDetails"]{padding:.4rem 1.1rem 1.2rem;}
.stTabs [role="tablist"]{gap:.3rem;flex-wrap:wrap;
  border-bottom:1px solid rgba(var(--acc-rgb),.25);}
[data-testid="stTab"]{padding:.5rem .9rem !important;}
[data-testid="stTab"] p{font-family:var(--font-m) !important;
  font-size:.72rem !important;letter-spacing:.14em;text-transform:uppercase;}
[data-testid="stTab"][aria-selected="true"]{
  box-shadow:inset 0 -2px 0 var(--acc);background:rgba(var(--acc-rgb),.08);}
[data-testid="stTab"][aria-selected="true"] p{color:var(--acc) !important;}
[data-testid="stToast"]{background:rgba(5,8,12,.96) !important;
  border:1px solid var(--acc);border-left:4px solid var(--acc);
  box-shadow:0 0 30px rgba(var(--acc-rgb),.35);border-radius:2px;}
[data-testid="stToast"] p{font-family:var(--font-m);font-size:.8rem;}
[data-testid="stImage"] img{border:1px solid rgba(var(--acc-rgb),.3);}
[data-testid="stImageCaption"],[data-testid="stCaptionContainer"]{
  font-family:var(--font-m);font-size:.7rem;letter-spacing:.04em;}
[data-testid="stVegaLiteChart"]{margin:.2rem 0 .4rem;}
[data-testid="stJson"]{background:rgba(3,6,10,.7);padding:.6rem;}
[data-testid="stPopoverBody"]{background:#070a0f;
  border:1px solid rgba(var(--acc-rgb),.4);}

/* ---------- nav bar ---------- */
.st-key-navbar{padding:.55rem .7rem;border:1px solid rgba(var(--acc-rgb),.22);
  background:rgba(3,5,8,.55);backdrop-filter:blur(10px);
  justify-content:center;gap:.4rem !important;}
.st-key-navbar a[data-testid="stPageLink-NavLink"]{padding:.35rem .8rem;
  border:1px solid transparent;border-radius:2px;}
.st-key-navbar a[data-testid="stPageLink-NavLink"]:hover{
  border-color:rgba(var(--acc-rgb),.5);background:rgba(var(--acc-rgb),.08);}
.st-key-navbar a p{font-family:var(--font-d) !important;font-size:.66rem;
  letter-spacing:.16em;text-transform:uppercase;}
.st-key-navbar a[href$="/%URL%"]{border-color:var(--acc);
  background:rgba(var(--acc-rgb),.14);box-shadow:0 0 16px
  rgba(var(--acc-rgb),.3);}
.st-key-navbar a[href$="/%URL%"] p{color:var(--acc) !important;}

/* ---------- page header ---------- */
.hdr{text-align:center;padding:.6rem 0 .2rem;}
.hdr-kicker{display:inline-flex;align-items:center;gap:.55rem;
  font-family:var(--font-m);font-size:.68rem;letter-spacing:.28em;
  color:var(--ink);text-transform:uppercase;}
.hdr-kicker .dot{width:7px;height:7px;background:var(--acc);
  box-shadow:0 0 10px var(--acc);animation:blink 1.6s steps(2) infinite;}
.hdr-title{font-family:var(--font-d) !important;font-weight:900 !important;
  font-size:clamp(1.9rem,5.4vw,3.4rem) !important;
  letter-spacing:.12em !important;
  margin:.5rem 0 .3rem !important;padding:0 !important;
  line-height:1.1 !important;
  background:linear-gradient(90deg,#fff 0%,var(--acc) 45%,var(--acc2) 100%);
  -webkit-background-clip:text;background-clip:text;color:transparent;
  filter:drop-shadow(0 0 18px rgba(var(--acc-rgb),.35));}
.hdr-sub{color:var(--ink);font-size:1rem;max-width:640px;margin:0 auto;}
.hdr-rule{display:flex;align-items:center;gap:.8rem;margin:1.1rem auto 0;
  max-width:560px;}
.hdr-rule i{flex:1;height:1px;background:linear-gradient(90deg,transparent,
  var(--acc));}
.hdr-rule i:last-child{background:linear-gradient(90deg,var(--acc),
  transparent);}
.hdr-rule span{font-family:var(--font-m);font-size:.62rem;letter-spacing:.3em;
  color:var(--acc);}

/* ---------- section label ---------- */
.sec{display:flex;align-items:center;gap:.75rem;margin:.1rem 0 .1rem;}
.sec-code{font-family:var(--font-m);font-size:.62rem;color:#03060a;
  background:var(--acc);padding:.15rem .45rem;letter-spacing:.12em;}
.sec-title{font-family:var(--font-d);font-size:.86rem;letter-spacing:.18em;
  text-transform:uppercase;color:#f1f5f9;white-space:nowrap;}
.sec i{flex:1;height:1px;background:linear-gradient(90deg,
  rgba(var(--acc-rgb),.6),transparent);}

/* ---------- tiles ---------- */
.tiles{display:grid;grid-template-columns:repeat(var(--n),minmax(0,1fr));
  gap:var(--gap);}
.tile{position:relative;padding:1rem 1.05rem;background:var(--panel);
  border:1px solid rgba(var(--acc-rgb),.25);min-height:96px;
  display:flex;flex-direction:column;justify-content:space-between;
  backdrop-filter:blur(8px);}
.tile::before{content:"";position:absolute;top:-1px;left:-1px;width:12px;
  height:12px;border-top:2px solid var(--acc);
  border-left:2px solid var(--acc);}
.tile-label{font-family:var(--font-m);font-size:.62rem;letter-spacing:.18em;
  color:var(--ink);text-transform:uppercase;}
.tile-value{font-family:var(--font-d);font-size:1.45rem;font-weight:700;
  color:#fff;line-height:1.2;margin-top:.35rem;word-break:break-word;}
.tile-value small{font-size:.7rem;color:var(--acc);margin-left:.25rem;}
.tile-hint{font-family:var(--font-m);font-size:.62rem;color:var(--acc);
  margin-top:.3rem;opacity:.85;}

/* ---------- signals (alerts) ---------- */
.signal{display:flex;gap:.8rem;align-items:flex-start;padding:.75rem 1rem;
  border:1px solid var(--sc);border-left:4px solid var(--sc);
  background:linear-gradient(90deg,color-mix(in srgb,var(--sc) 14%,
  transparent),
  transparent 80%);font-size:.9rem;}
.signal b{font-family:var(--font-m);font-size:.66rem;letter-spacing:.16em;
  color:var(--sc);text-transform:uppercase;display:block;margin-bottom:.15rem;}
.signal .sig-ico{color:var(--sc);flex:none;margin-top:.1rem;}
.signals{display:flex;flex-direction:column;gap:.6rem;}

/* ---------- holo table ---------- */
.holo-wrap{width:100%;}
table.holo{width:100%;border-collapse:separate;border-spacing:0 6px;
  font-family:var(--font-m);font-size:.78rem;table-layout:auto;}
.holo th{font-family:var(--font-d);font-size:.58rem;letter-spacing:.16em;
  color:var(--acc);text-align:left;padding:.35rem .7rem;font-weight:500;
  text-transform:uppercase;border-bottom:1px solid rgba(var(--acc-rgb),.35);}
.holo td{padding:.62rem .7rem;background:rgba(255,255,255,.028);
  border-top:1px solid rgba(var(--acc-rgb),.12);
  border-bottom:1px solid rgba(var(--acc-rgb),.12);vertical-align:middle;
  word-break:break-word;color:#dbe4ee;}
.holo td:first-child{border-left:2px solid rgba(var(--acc-rgb),.7);}
.holo td:last-child{border-right:1px solid rgba(var(--acc-rgb),.12);}
.holo tr:hover td{background:rgba(var(--acc-rgb),.08);}
.holo .strong{color:#fff;font-family:var(--font-b);font-weight:600;
  font-size:.86rem;}
.holo .dim{color:var(--ink);}
.holo .nw{white-space:nowrap;}
.bar{position:relative;height:6px;min-width:70px;background:rgba(255,255,255,.08);}
.bar i{position:absolute;left:0;top:0;bottom:0;
  background:linear-gradient(90deg,var(--acc2),var(--acc));
  box-shadow:0 0 8px rgba(var(--acc-rgb),.7);}
.bar-num{font-size:.68rem;color:var(--ink);margin-top:.25rem;display:block;}
.chip{display:inline-flex;align-items:center;gap:.35rem;padding:.2rem .55rem;
  font-family:var(--font-m);font-size:.64rem;letter-spacing:.12em;
  text-transform:uppercase;border:1px solid var(--cc);color:var(--cc);
  background:color-mix(in srgb,var(--cc) 10%,transparent);white-space:nowrap;}
.chip::before{content:"";width:6px;height:6px;background:var(--cc);
  box-shadow:0 0 8px var(--cc);}
.tip{position:relative;display:inline-block;cursor:pointer;outline:none;}
.tip .chip{cursor:pointer;}
.tip .chip::after{content:"?";font-size:.6rem;margin-left:.15rem;
  opacity:.75;}
.tip-body{position:absolute;right:0;top:calc(100% + 9px);
  width:min(320px,80vw);padding:.75rem .9rem;background:rgba(4,6,9,.97);
  border:1px solid var(--cc);border-top:3px solid var(--cc);color:#e6edf3;
  font-family:var(--font-m);font-size:.72rem;line-height:1.5;
  text-transform:none;letter-spacing:0;white-space:normal;text-align:left;
  opacity:0;visibility:hidden;transform:translateY(-6px);
  transition:opacity .15s,transform .15s,visibility .15s;z-index:60;
  box-shadow:0 14px 40px rgba(0,0,0,.65),0 0 20px
  color-mix(in srgb,var(--cc) 30%,transparent);pointer-events:none;}
.tip-body b{display:block;color:var(--cc);font-size:.62rem;
  letter-spacing:.16em;
  text-transform:uppercase;margin-bottom:.3rem;}
.tip-body ul{margin:.2rem 0 0 1rem;padding:0;}
.tip-body li{font-family:var(--font-m);font-size:.7rem;margin:.1rem 0;}
.tip:hover .tip-body,.tip:focus .tip-body,.tip:focus-within .tip-body,
.tip:active .tip-body{opacity:1;visibility:visible;transform:none;}
.tip:focus .chip{box-shadow:0 0 0 2px var(--cc);}
.holo-hint{font-family:var(--font-m);font-size:.64rem;color:var(--ink);
  letter-spacing:.06em;margin-top:.2rem;}

/* ---------- empty state ---------- */
.empty{text-align:center;padding:2.2rem 1rem;border:1px dashed
  rgba(var(--acc-rgb),.35);background:var(--panel);}
.empty .svgi{margin:0 auto;opacity:.9;}
.empty h4{font-family:var(--font-d);letter-spacing:.14em;margin:.8rem 0 .3rem;
  font-size:.95rem;}
.empty p{color:var(--ink);margin:0;}

/* ---------- equal-height panels in a row ---------- */
[data-testid="stHorizontalBlock"]{align-items:stretch !important;}
[data-testid="stColumn"]>[data-testid="stVerticalBlock"]{height:100%;}
[data-testid="stLayoutWrapper"]:has(>[class*="st-key-panel"]){
  flex:1 1 auto;display:flex;flex-direction:column;}
[data-testid="stLayoutWrapper"]>[class*="st-key-panel"]{flex:1 1 auto;}

/* ---------- panels (keyed containers) ---------- */
[class*="st-key-panel"]{position:relative;padding:var(--pad);
  background:var(--panel);border:1px solid rgba(var(--acc-rgb),.28);
  backdrop-filter:blur(10px);}

/* ---------- delay banner ---------- */
.delay{display:flex;gap:.9rem;align-items:center;padding:.85rem 1rem;
  border:1px solid #ffd166;background:rgba(40,30,0,.6);
  animation:pulse 1.6s ease-in-out infinite;}
.delay b{font-family:var(--font-d);font-size:.72rem;letter-spacing:.16em;
  color:#ffd166;display:block;}
.delay span{font-family:var(--font-m);font-size:.74rem;color:#f5e6b8;}
.spinner{width:22px;height:22px;flex:none;border:2px solid
  rgba(255,209,102,.25);border-top-color:#ffd166;border-radius:50%;
  animation:spin .8s linear infinite;}

@keyframes blink{50%{opacity:.2}}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes pulse{50%{box-shadow:0 0 24px rgba(255,209,102,.35)}}
@keyframes sweep{0%{transform:translateX(-120%)}
  100%{transform:translateX(320%)}}

/* ---------- field cards ---------- */
.fgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));
  gap:.75rem;}
.fcard{position:relative;display:flex;flex-direction:column;gap:.55rem;
  min-width:0;padding:.85rem .95rem .8rem;background:rgba(255,255,255,.03);
  border:1px solid rgba(var(--acc-rgb),.16);border-left:3px solid var(--sc);
  transition:background .2s,border-color .2s;}
.fcard:hover{background:rgba(var(--acc-rgb),.07);
  border-color:rgba(var(--acc-rgb),.4);border-left-color:var(--sc);}
.fcard.wide{grid-column:1 / -1;}
.fc-top{display:flex;justify-content:space-between;align-items:flex-start;
  gap:.6rem;}
.fc-label{font-family:var(--font-m);font-size:.62rem;letter-spacing:.14em;
  text-transform:uppercase;color:var(--ink);line-height:1.45;
  padding-top:.25rem;word-break:normal;overflow-wrap:normal;}
.fc-value{font-family:var(--font-b);font-weight:600;font-size:1rem;
  color:#fff;line-height:1.4;overflow-wrap:anywhere;}
.fc-value .dim{color:var(--ink);font-weight:400;font-size:.88rem;}
.fc-value ul{margin:0;padding-left:1.05rem;display:grid;gap:.15rem;}
.fc-value li{font-size:.9rem;font-weight:500;color:#e6edf3;}
.fcard.wide .fc-value ul{grid-template-columns:repeat(auto-fill,
  minmax(220px,1fr));column-gap:1.4rem;}
.fc-foot{display:flex;align-items:center;gap:.7rem;margin-top:auto;}
.fc-foot .bar{flex:1;min-width:0;}
.fc-meta{font-family:var(--font-m);font-size:.62rem;color:var(--ink);
  white-space:nowrap;}
.holo td{word-break:normal;overflow-wrap:break-word;}
.holo .strong{word-break:normal;overflow-wrap:normal;}

/* ---------- page transition layer ---------- */
.pgx{position:fixed;inset:0;z-index:9990;pointer-events:none;}
[data-testid="stElementContainer"]:has(.pgx),
[data-testid="stElementContainer"]:has(.fx){position:absolute !important;
  width:0 !important;height:0 !important;margin:0 !important;}
@media (prefers-reduced-motion:reduce){
  .pgx{display:none !important;}
  %CONTENT%{animation:none !important;}
}

/* ---------- responsive ---------- */
@media (max-width:900px){
  .tiles.n6{grid-template-columns:repeat(3,minmax(0,1fr));}
  .tiles.n5{grid-template-columns:repeat(3,minmax(0,1fr));}
}
@media (max-width:700px){
  :root{--gap:1rem;--pad:1rem;}

  [data-testid="stMainBlockContainer"]{
    padding:2.8rem .85rem 3.2rem !important;}
  .tiles,.tiles.n6,.tiles.n5,.tiles.n4{grid-template-columns:repeat(2,
    minmax(0,1fr));}
  .tiles.n3{grid-template-columns:1fr;}
  .tile{min-height:84px;}
  .tile-value{font-size:1.15rem;}
  .st-key-navbar a p{display:none;}
  .st-key-navbar a[data-testid="stPageLink-NavLink"]{padding:.45rem .7rem;}
  table.holo,.holo tbody,.holo tr,.holo td{display:block;width:100%;}
  table.holo{border-spacing:0;}
  .holo thead{display:none;}
  .holo tr{margin-bottom:.8rem;border:1px solid rgba(var(--acc-rgb),.3);
    border-left:3px solid var(--acc);background:rgba(255,255,255,.025);}
  .holo td{display:grid;grid-template-columns:34% minmax(0,1fr);gap:.6rem;
    align-items:center;border:none !important;background:transparent;
    padding:.5rem .8rem;}
  .holo td::before{content:attr(data-label);font-family:var(--font-d);
    font-size:.55rem;letter-spacing:.14em;color:var(--acc);
    text-transform:uppercase;}
  .holo tr:hover td{background:transparent;}
  .tip{display:block;}
  .tip-body{position:static;display:none;width:auto;margin-top:.55rem;
    transform:none;}
  .tip:hover .tip-body,.tip:focus .tip-body,.tip:focus-within .tip-body,
  .tip:active .tip-body{display:block;}
  .sec-title{font-size:.74rem;white-space:normal;}
  .fgrid{grid-template-columns:1fr;}
  .fcard.wide .fc-value ul{grid-template-columns:1fr;}
  .fc-top{flex-wrap:wrap;}
  .fcard .tip{flex-basis:100%;}
  .hdr-sub{font-size:.9rem;}
}
"""


# ----------------------------------------------------- page-specific CSS ---
PAGE_CSS = {
    # Scan Lab: sharp bracketed panels, a scan line sweeping each panel
    "scan": """
[class*="st-key-panel"]{border-radius:0;overflow:hidden;}
[class*="st-key-panel"]::before{content:"";position:absolute;top:-1px;
  left:-1px;width:26px;height:26px;border-top:2px solid var(--acc);
  border-left:2px solid var(--acc);}
[class*="st-key-panel"]::after{content:"";position:absolute;top:0;left:0;
  width:30%;height:2px;background:linear-gradient(90deg,transparent,
  var(--acc),transparent);animation:sweep 3.6s linear infinite;}
.tile{clip-path:polygon(0 0,calc(100% - 14px) 0,100% 14px,100% 100%,0 100%);}
""",
    # Vault: rounded holographic glass with gradient rims
    "vault": """
[class*="st-key-panel"]{border-radius:16px;border:1px solid transparent;
  background:linear-gradient(var(--panel),var(--panel)) padding-box,
  linear-gradient(135deg,rgba(199,125,255,.7),rgba(255,79,216,.15),
  rgba(199,125,255,.5)) border-box;box-shadow:inset 0 0 40px
  rgba(199,125,255,.08),0 10px 40px rgba(0,0,0,.35);}
.tile{border-radius:14px;}
.tile::before{display:none;}
.tile::after{content:"";position:absolute;right:12px;top:12px;width:14px;
  height:16px;background:var(--acc);opacity:.6;clip-path:polygon(50% 0,100%
  25%,100% 75%,50% 100%,0 75%,0 25%);}
.holo td:first-child{border-left:none;border-radius:10px 0 0 10px;}
.holo td:last-child{border-radius:0 10px 10px 0;}
[data-testid="stExpander"] details{border-radius:14px;}
.sec-code{border-radius:20px;}
""",
    # Insights: dashboard cards with a glowing top bar
    "insights": """
[class*="st-key-panel"]{border:1px solid rgba(255,176,32,.22);
  border-top:3px solid var(--acc);box-shadow:0 -12px 30px -18px var(--acc)
  inset,0 12px 40px rgba(0,0,0,.35);}
.tile{border-top:3px solid var(--acc);}
.tile::before{display:none;}
.tile-value{color:var(--acc);text-shadow:0 0 18px rgba(255,176,32,.45);}
""",
    # Codex: terminal / blueprint windows with traffic-light header
    "codex": """
[class*="st-key-panel"]{border:1px dashed rgba(0,255,156,.45);
  padding-top:2.6rem;}
[class*="st-key-panel"]::before{content:"\\25CF  \\25CF  \\25CF";
  position:absolute;top:0;left:0;right:0;height:1.8rem;padding:.35rem .9rem;
  font-size:.6rem;letter-spacing:.2em;color:var(--acc);
  background:rgba(0,255,156,.07);border-bottom:1px dashed rgba(0,255,156,.35);
  font-family:var(--font-m);}
.tile{border-style:dashed;}
""",
    "home": "",
}


# ---------------------------------------------------- page transitions ---
# Every page enters differently: an overlay (.pgx) plays once when the page
# mounts and the content block animates in. Reruns on the same page do not
# replay them (same element, same animation name).
TRANSITIONS: dict[str, tuple[str, str]] = {
    # CRT power-on: a white line expands into the screen, then fades
    "home": ("""
.pgx-home{background:#000;animation:pgxFade 1.15s cubic-bezier(.7,0,.3,1)
  forwards;}
.pgx-home::before{content:"";position:absolute;left:50%;top:50%;width:0;
  height:2px;background:#fff;transform:translate(-50%,-50%);
  box-shadow:0 0 26px 6px rgba(255,255,255,.65);
  animation:crtLine 1.15s ease forwards;}
@keyframes crtLine{0%{width:0;height:2px;opacity:1}
  35%{width:100vw;height:2px;opacity:1}
  65%{width:100vw;height:100vh;opacity:.12}100%{width:100vw;height:100vh;
  opacity:0}}
@keyframes pgxFade{0%,38%{opacity:1}100%{opacity:0}}
%CONTENT%{animation:homeIn 1.3s ease backwards;}
@keyframes homeIn{0%,45%{opacity:0}100%{opacity:1}}
""", '<div class="pgx pgx-home"></div>'),
    # Scanner sweep: a beam travels down and reveals the page
    "scan": ("""
.pgx-scan{background:repeating-linear-gradient(0deg,rgba(0,229,255,.10) 0 1px,
  transparent 1px 4px),linear-gradient(180deg,#003049,#000a12);
  animation:scanReveal 1s cubic-bezier(.65,0,.35,1) forwards;}
.pgx-beam{position:fixed;left:0;right:0;top:0;height:3px;z-index:9991;
  pointer-events:none;background:linear-gradient(90deg,transparent,#00e5ff,
  #fff,#00e5ff,transparent);box-shadow:0 0 32px 8px rgba(0,229,255,.55);
  animation:beamDown 1s cubic-bezier(.65,0,.35,1) forwards;}
@keyframes scanReveal{from{clip-path:inset(0 0 0 0)}
  to{clip-path:inset(100% 0 0 0)}}
@keyframes beamDown{0%{top:0;opacity:1}90%{opacity:1}
  100%{top:100%;opacity:0}}
%CONTENT%{animation:scanIn .9s .2s
  cubic-bezier(.2,.8,.2,1) backwards;}
@keyframes scanIn{from{opacity:0;transform:translateY(18px)}
  to{opacity:1;transform:none}}
""", '<div class="pgx pgx-scan"></div><div class="pgx-beam"></div>'),
    # Hologram materialise: violet hex field dissolves, content de-blurs
    "vault": ("""
.pgx-vault{background:radial-gradient(circle at 50% 45%,
  rgba(199,125,255,.45),rgba(12,0,24,.96) 62%),%HEX%;background-size:auto,
  56px 96px;animation:holoOut 1.05s ease forwards;}
@keyframes holoOut{0%{opacity:1;transform:scale(1);filter:none}
  55%{opacity:.75}100%{opacity:0;transform:scale(1.18);filter:blur(10px)}}
%CONTENT%{animation:vaultIn 1.1s ease backwards;}
@keyframes vaultIn{0%{opacity:0;filter:blur(16px) hue-rotate(70deg);
  transform:scale(.96)}60%{opacity:1}100%{opacity:1;filter:none;
  transform:none}}
""", '<div class="pgx pgx-vault"></div>'),
    # Bar curtain: amber bars drop away like a chart, dashboard tilts up
    "insights": ("""
.pgx-ins{display:flex;}
.pgx-ins i{flex:1;background:linear-gradient(180deg,rgba(255,176,32,.95),
  #6b3300 55%,#1a0b00);
  border-right:1px solid rgba(255,176,32,.35);transform-origin:bottom;
  animation:barDrop .75s cubic-bezier(.7,0,.3,1) forwards;}
.pgx-ins i:nth-child(2){animation-delay:.05s}
.pgx-ins i:nth-child(3){animation-delay:.1s}
.pgx-ins i:nth-child(4){animation-delay:.15s}
.pgx-ins i:nth-child(5){animation-delay:.2s}
.pgx-ins i:nth-child(6){animation-delay:.25s}
.pgx-ins i:nth-child(7){animation-delay:.3s}
.pgx-ins i:nth-child(8){animation-delay:.35s}
@keyframes barDrop{to{transform:scaleY(0)}}
%CONTENT%{animation:insIn 1s .35s
  cubic-bezier(.2,.8,.2,1) backwards;}
@keyframes insIn{from{opacity:0;transform:perspective(1200px) rotateX(10deg)
  translateY(36px)}to{opacity:1;transform:none}}
""", '<div class="pgx pgx-ins">' + "<i></i>" * 8 + "</div>"),
    # Terminal boot: lines type in, a diagonal wipe, a glitch jolt
    "codex": ("""
.pgx-codex{background:#000a06;padding:20vh 9vw;font-family:var(--font-m);
  font-size:.8rem;letter-spacing:.14em;color:#00ff9c;
  animation:codexWipe 1.25s cubic-bezier(.7,0,.3,1) forwards;}
.pgx-codex p{margin:0 0 .5rem;opacity:0;animation:typeIn .01s forwards;}
.pgx-codex p:nth-child(1){animation-delay:.05s}
.pgx-codex p:nth-child(2){animation-delay:.2s}
.pgx-codex p:nth-child(3){animation-delay:.35s}
.pgx-codex p:nth-child(4){animation-delay:.5s}
@keyframes typeIn{to{opacity:1}}
@keyframes codexWipe{0%,58%{clip-path:polygon(0 0,100% 0,100% 100%,0 100%)}
  100%{clip-path:polygon(118% 0,118% 0,100% 100%,100% 100%)}}
%CONTENT%{animation:codexIn 1.4s ease backwards;}
@keyframes codexIn{0%,52%{opacity:0;transform:none}
  58%{opacity:1;transform:translateX(-10px) skewX(5deg)}
  64%{transform:translateX(7px) skewX(-3deg)}70%{transform:translateX(-3px)}
  76%,100%{opacity:1;transform:none}}
""", '<div class="pgx pgx-codex"><p>&gt; BOOT CODEX.SYS</p>'
     '<p>&gt; LOADING PIPELINE MAP ......... OK</p>'
     '<p>&gt; MOUNTING KNOWLEDGE BASE ...... OK</p>'
     '<p>&gt; ACCESS GRANTED_</p></div>'),
}


def _art_layers(page: str, p: Palette) -> str:
    """Background-image layers for the fixed art overlay of a page."""
    c = _rgba(p, 0.30)
    c2 = _rgba(p, 0.18)
    layers = {
        "scan": [
            (art.scanned_page(c), "right -70px top 90px / min(46vw,520px)"),
            (art.scanned_page(c2), "left -120px bottom -60px / "
                                   "min(38vw,420px)"),
            (art.circuit(c2), "left -40px top 60px / min(40vw,460px)"),
        ],
        "vault": [
            (art.data_stack(c), "right -60px bottom -20px / min(44vw,520px)"),
            (art.hex_lattice(c2), "left top / 56px 96px"),
        ],
        "insights": [
            (art.chart_art(c), "right -40px top 110px / min(46vw,540px)"),
            (art.chart_art(c2), "left -90px bottom -30px / min(40vw,460px)"),
        ],
        "codex": [
            (art.neural_net(c), "right -40px top 100px / min(44vw,500px)"),
            (art.flow_chart(c2), "left -40px bottom 10px / min(42vw,480px)"),
        ],
        "home": [],
    }[page]
    parts = []
    for svg, pos in layers:
        repeat = "repeat" if "56px 96px" in pos else "no-repeat"
        parts.append(f"{art.data_uri(svg)} {pos} {repeat}")
    return ",".join(parts) or "none"


PAGE_URLS = {"home": "", "scan": "scan", "vault": "vault",
             "insights": "insights", "codex": "codex"}


# Top-level content blocks of a page, minus the overlay and backdrop
# layers (animating their parent would hide or displace those layers).
CONTENT = ('[data-testid="stMainBlockContainer"]>'
           '[data-testid="stVerticalBlock"]>:not(:has(.pgx)):not(:has(.fx))')


def page_css(page: str) -> str:
    """Complete CSS for a page."""
    p = PALETTES[page]
    css = BASE_CSS
    for token, value in (("%ACC2%", p.acc2), ("%ACC%", p.acc),
                         ("%RGB%", p.rgb), ("%PANEL%", p.panel),
                         ("%INK%", p.ink), ("%BG%", p.bg),
                         ("%ART%", _art_layers(page, p)),
                         ("%GRID%", art.data_uri(art.grid(p.acc))),
                         ("%URL%", PAGE_URLS[page] or "__none__")):
        css = css.replace(token, value)
    transition = TRANSITIONS[page][0].replace(
        "%HEX%", art.data_uri(art.hex_lattice("rgba(199,125,255,0.35)")))
    return (css + PAGE_CSS[page] + transition).replace("%CONTENT%", CONTENT)


def apply_theme(page: str) -> Palette:
    """Inject the page CSS and its entrance transition; returns the palette.
    """
    st.html(f"<style>{page_css(page)}</style>")
    st.html(TRANSITIONS[page][1])
    return PALETTES[page]
