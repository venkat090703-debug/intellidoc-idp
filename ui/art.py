"""Line-art SVG used as page backgrounds and icons.

Everything is drawn in code (no image files) so it scales to any screen,
takes the colour of the page it is on and adds no download weight.
Each page gets art that matches its job: scanned pages with OCR boxes
for the Scan Lab, database stacks for the Vault, charts for Insights and
a neural network / flow chart for the Codex.
"""

from __future__ import annotations

from urllib.parse import quote

SVG_NS = "http://www.w3.org/2000/svg"


def data_uri(svg: str) -> str:
    """CSS ``url()`` value for an inline SVG."""
    return f'url("data:image/svg+xml;utf8,{quote(svg)}")'


def _svg(view_box: str, body: str, color: str, width: float = 1.2) -> str:
    return (f"<svg xmlns='{SVG_NS}' viewBox='{view_box}' fill='none' "
            f"stroke='{color}' stroke-width='{width}' "
            f"stroke-linecap='round' stroke-linejoin='round'>{body}</svg>")


# ----------------------------------------------------------- backgrounds ---
_LINE_LENGTHS = (190, 150, 215, 120, 200, 170, 95, 205, 140, 185, 160, 110)


def scanned_page(color: str) -> str:
    """A document with text lines, OCR boxes, a reticle and a scan beam."""
    lines = "".join(
        f"<line x1='90' y1='{150 + i * 24}' x2='{90 + n}' "
        f"y2='{150 + i * 24}' stroke-opacity='.75'/>"
        for i, n in enumerate(_LINE_LENGTHS))
    boxes = "".join(
        f"<rect x='82' y='{141 + i * 24}' width='{_LINE_LENGTHS[i] + 16}' "
        f"height='18' stroke-dasharray='4 3' stroke-opacity='.9'/>"
        for i in (0, 2, 4, 7, 9))
    body = (
        "<path d='M60 30h210l70 70v400H60z'/><path d='M270 30v70h70'/>"
        "<rect x='90' y='64' width='120' height='30' stroke-opacity='.9'/>"
        "<line x1='90' y1='112' x2='300' y2='112' stroke-opacity='.5'/>"
        f"{lines}{boxes}"
        "<circle cx='300' cy='420' r='34'/><circle cx='300' cy='420' r='4'/>"
        "<path d='M300 376v20M300 444v20M256 420h20M324 420h20'/>"
        "<rect x='30' y='262' width='340' height='2' fill='" + color +
        "' stroke='none'/>"
        "<path d='M20 40V10h30M380 40V10h-30M20 480v30h30M380 480v30h-30'/>")
    return _svg("0 0 400 520", body, color)


def circuit(color: str) -> str:
    """Circuit traces with pads: the 'electronics' feel of a scanner."""
    body = (
        "<path d='M0 60h120l30 30h110l20-20h120'/>"
        "<path d='M0 140h60l40 40h200l40-40h60'/>"
        "<path d='M0 230h160l30-30h80l30 30h100'/>"
        "<path d='M80 0v40l20 20M220 0v60l-20 30M330 0v70'/>"
        "<path d='M120 300v-40l30-30M260 300v-70'/>"
        "<circle cx='120' cy='60' r='4'/><circle cx='260' cy='90' r='4'/>"
        "<circle cx='100' cy='180' r='4'/><circle cx='300' cy='180' r='4'/>"
        "<circle cx='190' cy='200' r='4'/><circle cx='300' cy='230' r='4'/>"
        "<rect x='150' y='110' width='60' height='40' rx='2'/>"
        "<path d='M160 110v-8M175 110v-8M190 110v-8M200 110v-8"
        "M160 150v8M175 150v8M190 150v8M200 150v8'/>")
    return _svg("0 0 400 300", body, color, 1)


def grid(color: str, size: int = 44) -> str:
    """Small tile for a repeating HUD grid."""
    body = (f"<path d='M{size} 0H0V{size}' stroke-opacity='.5'/>"
            f"<path d='M{size / 2 - 3} {size / 2}h6M{size / 2} "
            f"{size / 2 - 3}v6' stroke-opacity='.8'/>")
    return _svg(f"0 0 {size} {size}", body, color, 0.6)


def hex_lattice(color: str) -> str:
    """Hexagon lattice tile (vault / storage feel)."""
    body = ("<path d='M28 2l26 15v30L28 62 2 47V17z'/>"
            "<path d='M28 62v34M2 47l-26 15M54 47l26 15'/>")
    return _svg("0 0 56 96", body, color, 0.8)


def data_stack(color: str) -> str:
    """Database cylinders and filed folders."""
    cyl = ""
    for i, y in enumerate((60, 150, 240)):
        cyl += (f"<ellipse cx='120' cy='{y}' rx='90' ry='22'/>"
                f"<path d='M30 {y}v60c0 12 40 22 90 22s90-10 90-22v-60'/>"
                f"<circle cx='{180 - i * 6}' cy='{y + 48}' r='3'/>"
                f"<line x1='50' y1='{y + 48}' x2='110' y2='{y + 48}'/>")
    folders = "".join(
        f"<path d='M{260 + i * 14} {80 + i * 70}h50l12 14h70v90h-132z' "
        f"stroke-opacity='{0.9 - i * 0.2}'/>" for i in range(3))
    body = (cyl + folders +
            "<path d='M210 120h40M210 210h40M210 300h40' "
            "stroke-dasharray='3 4'/>"
            "<path d='M10 10h40M10 10v40M390 370h-40M390 370v-40'/>")
    return _svg("0 0 400 380", body, color)


def chart_art(color: str) -> str:
    """Axes, bars, a trend line, a donut and a radar - analytics."""
    bars = "".join(
        f"<rect x='{50 + i * 34}' y='{260 - h}' width='20' height='{h}' "
        f"stroke-opacity='.85'/>"
        for i, h in enumerate((70, 120, 90, 160, 130, 190)))
    body = (
        "<path d='M40 40v220h240'/>" + bars +
        "<polyline points='60,190 94,150 128,170 162,100 196,120 230,60' "
        "stroke-width='2'/>"
        "<circle cx='230' cy='60' r='5'/><circle cx='162' cy='100' r='4'/>"
        "<circle cx='340' cy='110' r='52'/><circle cx='340' cy='110' r='30'/>"
        "<path d='M340 58a52 52 0 0 1 49 70' stroke-width='6' "
        "stroke-opacity='.8'/>"
        "<polygon points='340,190 380,215 372,262 308,262 300,215' "
        "stroke-opacity='.8'/>"
        "<polygon points='340,205 365,220 360,250 320,250 315,220'/>"
        "<path d='M340 190v40M300 215l40 15M380 215l-40 15' "
        "stroke-opacity='.4'/>")
    return _svg("0 0 400 300", body, color)


def neural_net(color: str) -> str:
    """Layered neural network - the 'how it thinks' art for the Codex."""
    layers = [(60, (60, 130, 200, 270)), (160, (40, 105, 170, 235, 300)),
              (260, (80, 160, 240)), (350, (130, 190))]
    edges, nodes = "", ""
    for (x1, ys1), (x2, ys2) in zip(layers, layers[1:], strict=False):
        for y1 in ys1:
            for y2 in ys2:
                edges += (f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' "
                          f"stroke-opacity='.35'/>")
    for x, ys in layers:
        for y in ys:
            nodes += f"<circle cx='{x}' cy='{y}' r='9'/>"
            nodes += f"<circle cx='{x}' cy='{y}' r='3' fill='{color}'/>"
    return _svg("0 0 400 340", edges + nodes, color)


def flow_chart(color: str) -> str:
    """Boxes and arrows: a pipeline blueprint."""
    body = (
        "<rect x='20' y='30' width='90' height='44'/>"
        "<rect x='160' y='30' width='90' height='44'/>"
        "<rect x='300' y='30' width='90' height='44'/>"
        "<path d='M110 52h50M250 52h50M345 74v50'/>"
        "<path d='M152 47l8 5-8 5M292 47l8 5-8 5M340 116l5 8 5-8'/>"
        "<path d='M345 124l45 30-45 30-45-30z'/>"
        "<path d='M300 154h-50M200 154h-50'/>"
        "<rect x='160' y='132' width='90' height='44' rx='22'/>"
        "<rect x='20' y='132' width='90' height='44'/>"
        "<path d='M65 176v40'/><ellipse cx='65' cy='226' rx='40' ry='10'/>"
        "<path d='M25 226v34c0 6 18 10 40 10s40-4 40-10v-34'/>"
        "<path d='M40 46h50M40 58h30M180 46h50M180 58h40M320 46h50' "
        "stroke-opacity='.5'/>")
    return _svg("0 0 400 290", body, color)


def radar_rings(color: str) -> str:
    """Concentric HUD rings with tick marks (home page)."""
    ticks = "".join(
        f"<line x1='200' y1='12' x2='200' y2='{22 if i % 3 else 30}' "
        f"transform='rotate({i * 10} 200 200)'/>" for i in range(36))
    body = (
        "<circle cx='200' cy='200' r='188' stroke-opacity='.6'/>"
        "<circle cx='200' cy='200' r='150' stroke-dasharray='2 8'/>"
        "<circle cx='200' cy='200' r='112' stroke-opacity='.5'/>"
        "<path d='M200 50a150 150 0 0 1 130 75' stroke-width='3'/>"
        "<path d='M70 275a150 150 0 0 1-20-75' stroke-width='3'/>"
        "<path d='M200 0v40M200 360v40M0 200h40M360 200h40' "
        "stroke-opacity='.7'/>" + ticks)
    return _svg("0 0 400 400", body, color, 1)


def floor_doc(color: str) -> str:
    """Tilted document wireframe for the home page sides."""
    body = (
        "<path d='M40 20h150l50 50v250H40z'/><path d='M190 20v50h50'/>"
        "<path d='M70 100h120M70 125h140M70 150h90M70 175h130M70 200h100"
        "M70 225h140M70 250h70M70 275h110' stroke-opacity='.6'/>"
        "<rect x='62' y='140' width='108' height='20' stroke-dasharray='4 3'/>"
        "<rect x='62' y='215' width='158' height='20' stroke-dasharray='4 3'/>"
        "<path d='M20 50V0h50M260 290v50h-50'/>")
    return _svg("0 0 280 340", body, color)


# ------------------------------------------------------------------ icons ---
_ICON_BODIES = {
    "scan": "<path d='M6 3h9l4 4v14H6z'/><path d='M15 3v4h4'/>"
            "<path d='M2 13h20' stroke-width='2'/>",
    "vault": "<rect x='3' y='3' width='18' height='18' rx='1'/>"
             "<path d='M3 9h18M3 15h18M10 6h4M10 12h4M10 18h4'/>",
    "insights": "<path d='M4 20V11M10 20V4M16 20v-7M2 20h20'/>"
                "<path d='M4 8l6-4 6 6 5-3'/>",
    "codex": "<path d='M12 2l9 5v10l-9 5-9-5V7z'/>"
             "<path d='M12 12v10M3 7l9 5 9-5'/>",
    "home": "<path d='M3 11l9-8 9 8'/><path d='M5 10v10h14V10'/>"
            "<path d='M10 20v-6h4v6'/>",
    "ingest": "<path d='M12 15V3M7 8l5-5 5 5'/><path d='M4 15v6h16v-6'/>",
    "preprocess": "<path d='M4 6h9M17 6h3M4 12h3M11 12h9M4 18h11M19 18h1'/>"
                  "<circle cx='15' cy='6' r='2'/>"
                  "<circle cx='9' cy='12' r='2'/>"
                  "<circle cx='17' cy='18' r='2'/>",
    "ocr": "<path d='M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4'/>"
           "<path d='M8 10h8M8 14h5'/>",
    "clean": "<path d='M12 3l1.8 4.7 4.7 1.8-4.7 1.8L12 16l-1.8-4.7L5.5 9.5"
             "l4.7-1.8z'/>"
             "<path d='M19 15l.8 2 2 .8-2 .8-.8 2-.8-2-2-.8 2-.8z'/>",
    "classify": ("<path d='M3 12V3h9l9 9-9 9z'/>"
                 "<circle cx='7.5' cy='7.5' r='1.5'/>"),
    "ner": "<circle cx='5' cy='6' r='2'/><circle cx='19' cy='6' r='2'/>"
           "<circle cx='12' cy='12' r='2.5'/><circle cx='5' cy='18' r='2'/>"
           "<circle cx='19' cy='18' r='2'/>"
           "<path d='M7 7l3 3.5M17 7l-3 3.5M7 17l3-3.5M17 17l-3-3.5'/>",
    "validate": "<path d='M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z'/>"
                "<path d='M8.5 12l2.5 2.5 4.5-5'/>",
    "store": "<ellipse cx='12' cy='5' rx='7' ry='3'/>"
             "<path d='M5 5v14c0 1.7 3.1 3 7 3s7-1.3 7-3V5'/>"
             "<path d='M5 12c0 1.7 3.1 3 7 3s7-1.3 7-3'/>",
    "invoice": "<path d='M6 2h12v20l-3-2-3 2-3-2-3 2z'/>"
               "<path d='M9 7h6M9 11h6M9 15h3'/>",
    "id_card": "<rect x='2' y='5' width='20' height='14' rx='1'/>"
               "<circle cx='8' cy='11' r='2.5'/>"
               "<path d='M4.5 16.5c1-2 6-2 7 0'/>"
               "<path d='M14 9h5M14 13h4'/>",
    "resume": "<path d='M6 2h12v20H6z'/><circle cx='12' cy='8' r='2.5'/>"
              "<path d='M8.5 13.5c1.5-2 5.5-2 7 0M9 17h6'/>",
    "insurance_claim": "<path d='M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z'/>"
                       "<path d='M12 8v8M8 12h8'/>",
    "medical_record": "<rect x='4' y='4' width='16' height='17' rx='1'/>"
                      "<path d='M9 2h6v4H9zM12 10v6M9 13h6'/>",
    "utility_bill": "<path d='M6 2h12v20H6z'/>"
                    "<path d='M13 6l-3 5h3l-1 5 4-6h-3z'/>",
    "shipping_document": "<path d='M3 7l9-4 9 4v10l-9 4-9-4z'/>"
                         "<path d='M3 7l9 4 9-4M12 11v10'/>",
    "application_form": "<rect x='4' y='3' width='16' height='18' rx='1'/>"
                        "<path d='M8 8h2M12 8h4M8 12h2M12 12h4'/>"
                        "<path d='M8 16h2M12 16h4'/>",
    "report": "<path d='M5 3h14v18H5z'/><path d='M9 17v-4M12 17V9M15 17v-6'/>",
    "upload": "<path d='M12 16V4M7 9l5-5 5 5'/>"
              "<path d='M20 16v4H4v-4'/>",
    "review": "<circle cx='11' cy='11' r='7'/><path d='M21 21l-5-5'/>"
              "<path d='M8 11h6M11 8v6'/>",
    "bolt": "<path d='M13 2L4 14h7l-1 8 9-12h-7z'/>",
}


def icon(name: str, color: str = "#ffffff", size: int = 24,
         width: float = 1.6) -> str:
    """Icon (24 px grid) as a sanitiser-safe element."""
    body = _ICON_BODIES.get(name, _ICON_BODIES["scan"])
    svg = (f"<svg xmlns='{SVG_NS}' viewBox='0 0 24 24' fill='none' "
           f"stroke='{color}' stroke-width='{width}' stroke-linecap='round' "
           f"stroke-linejoin='round'>{body}</svg>")
    return img(svg, size, size)


def img(svg: str, width: int, height: int) -> str:
    """Element showing an SVG string as a CSS background.

    The sanitiser behind ``st.html`` drops ``<svg>`` and ``<img>``
    elements, but keeps ``style`` attributes, so the artwork is attached
    as a ``background-image`` data URI.
    """
    src = "data:image/svg+xml;utf8," + quote(svg)
    return (f'<span class="svgi" aria-hidden="true" style="display:block;'
            f'width:{width}px;height:{height}px;background:url(\'{src}\') '
            f'center / contain no-repeat;"></span>')


def emblem(color: str = "#e8edf2") -> str:
    """Home page emblem: hexagon, document and scan reticle."""
    body = (
        "<path d='M60 4l50 28v56l-50 28-50-28V32z' stroke-opacity='.9'/>"
        "<path d='M60 14l41 23v46l-41 23-41-23V37z' stroke-opacity='.35'/>"
        "<path d='M44 34h24l10 10v40H44z'/><path d='M68 34v10h10'/>"
        "<path d='M50 54h20M50 62h16M50 70h20' stroke-opacity='.7'/>"
        "<path d='M30 60h60' stroke-width='2.4'/>"
        "<path d='M36 30v-6h6M84 30v-6h-6M36 90v6h6M84 90v6h-6'/>")
    svg = (f"<svg xmlns='{SVG_NS}' viewBox='0 0 120 120' fill='none' "
           f"stroke='{color}' stroke-width='1.6' stroke-linecap='round' "
           f"stroke-linejoin='round'>{body}</svg>")
    return img(svg, 96, 96)
