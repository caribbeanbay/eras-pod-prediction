"""JOMS (Springer) figure style, final-size audit and export for Fig. 1-5 (ver1.1, 2026-12-16).

Shared by joms_fig1_design.py and the server wrappers joms_fig2.py ... joms_fig5.py. Runs on the laptop and on the
research server (matplotlib, numpy, Pillow). It reads no study file: every function works on a Figure that the
approved renderer has already drawn, and data_fingerprint() lets the callers prove that restyling changed no
plotted value, interval, mark, axis limit or legend text.

Final size. Figures are produced at the insertion width (WIDTH_IN = 6.8 in = 172.7 mm; Springer two-column width
174 mm) and placed in Word at 100%, so the font size in the figure is the printed size. The audit still converts
every size with  printed size = size in figure x insertion width / figure width.

Springer/JOMS rules checked (submission guidelines, 'Figure Lettering' and 'Accessibility'):
  lettering Helvetica or Arial family, 8-12 pt          FONT_SIZE_OUT_OF_RANGE, FONT_NOT_HELVETICA_OR_ARIAL_FAMILY
  every glyph in that font (no silent fallback)         GLYPH_MISSING
  lines at least 0.3 pt                                 LINE_TOO_THIN
  lettering contrast at least 4.5:1                     LOW_CONTRAST
  legend entries not distinguished by colour alone      LEGEND_COLOUR_ONLY
  no clipped, overlapping or invisible lettering        TEXT_CLIPPED, TEXT_OVERLAP, INVISIBLE_TEXT
  combination artwork 600 dpi (6.8 in -> 4,080 px)      raster files are written at DPI = 600
Codes only; no value, label text or path of study data is printed.

Output order (2026-12-17). finish() audits and exports into <out>/<stem>_staging; nothing there is final. The
wrapper re-checks its public source after rendering and only then calls publish(), which copies the files into
<out> without overwriting anything (exclusive create) and writes <stem>_manifest.json with status PASS last. On any
error before that, record_failure() removes this run's staged or half-published files, keeps a low-resolution
preview, and writes <stem>_FAILED_<time>.json (codes only). run_wrapper() puts the three together for the wrappers.
A folder that already holds <stem>.* or <stem>_* files (other than FAILED records) is refused.
"""
import hashlib
import io
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

WIDTH_IN = 6.8
DPI = 600
FONT_FAMILIES = ("Arial", "Helvetica", "Liberation Sans", "Arimo", "Nimbus Sans", "Nimbus Sans L", "TeX Gyre Heros")
MIN_PT, MAX_PT = 8.0, 12.0
MIN_LINE_PT = 0.3
MIN_CONTRAST = 4.5
SKIP = re.compile(r"SYNTHETIC")          # watermark of synthetic test renders; never part of a submission figure
PANEL = re.compile(r"^([A-Za-z])(\s{2,}\S.*)?$")
TICK_MARKERS = {0, 1, 2, 3, "|", "_"}
PDF_FONT_OK = re.compile(r"^(Arial|Helvetica|LiberationSans|Arimo|NimbusSans|NimbusSanL|TeXGyreHeros)", re.I)

class FigureCheckError(ValueError):
    """Fixed code, without values."""


def need(ok, code):
    if not ok:
        raise FigureCheckError(code)


def resolve_font(font_file=None):
    from matplotlib import font_manager as fm
    if font_file:
        fm.fontManager.addfont(str(font_file))
        name = fm.FontProperties(fname=str(font_file)).get_name()
        need(name in FONT_FAMILIES, "FONT_FILE_NOT_HELVETICA_OR_ARIAL_FAMILY")
        return name
    for family in FONT_FAMILIES:
        try:
            fm.findfont(fm.FontProperties(family=family), fallback_to_default=False)
            return family
        except ValueError:
            continue
    raise FigureCheckError("NO_HELVETICA_OR_ARIAL_FAMILY_FONT")


def rc(font):
    return {"font.family": [font], "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path",
            "axes.unicode_minus": True, "savefig.bbox": None, "savefig.facecolor": "white",
            "figure.facecolor": "white", "text.usetex": False,
            # mathtext (only used for 10^n scale labels, see superscripts_to_mathtext) in the same font
            "mathtext.fontset": "custom", "mathtext.rm": font, "mathtext.it": font + ":italic",
            "mathtext.bf": font + ":bold", "mathtext.sf": font, "mathtext.default": "regular"}


def set_family(fig, font):
    from matplotlib.text import Text
    for t in fig.findobj(Text):
        t.set_fontfamily(font)


# --------------------------------------------------------------------------------------------- panel labels
def is_panel_label(t):
    """A bold letter opening a title ('A   Average precision'), or a bold lone letter placed above an axes in axes
    coordinates ('A' at y >= 1). Status marks such as W, D or NE (placed at data rows) are never panel labels."""
    s = t.get_text()
    weight = t.get_fontweight()
    bold = weight == "bold" or weight == "heavy" or (isinstance(weight, (int, float)) and weight >= 600)
    m = PANEL.match(s)
    if not (bold and m) or SKIP.search(s):
        return False
    if m.group(2):
        return True
    ax = t.axes
    return ax is not None and t.get_transform() == ax.transAxes and t.get_position()[1] >= 1.0


def panel_labels(fig):
    from matplotlib.text import Text
    seen, out = set(), []
    for t in fig.findobj(Text):
        if id(t) not in seen and t.get_visible() and is_panel_label(t):
            seen.add(id(t))
            out.append(t)
    return out


def lowercase_panel_letters(fig, letters):
    """Upper-case panel letters -> lower case. Only the given letters are touched; 'W', 'N', 'NE', AP, AUROC, model
    and group names are never matched (single bold letter in `letters`, or a bold title that starts with one)."""
    changed = []
    for t in panel_labels(fig):
        s = t.get_text()
        if s[0] in letters:
            t.set_text(s[0].lower() + s[1:])
            changed.append(s[0])
    need(sorted(changed) == sorted(letters), "PANEL_LETTERS_NOT_AS_EXPECTED")
    return changed


_SUP = "\u207b\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"     # superscript minus, 0-9
_SUP_RE = re.compile("10([" + _SUP + "]+)")
_MATH_RE = re.compile(r"\$\\mathregular\{10\^\{(-?[0-9]+)\}\}\$")


def superscripts_to_mathtext(fig):
    """Arial has no superscript minus (U+207B) and not every superscript digit. Scale labels such as '(x10^-5)'
    written with Unicode superscripts are rewritten as mathtext in the same font; the rewrite must give back the
    original text exactly. Returns the number of rewritten labels."""
    from matplotlib.text import Text
    to_plain = str.maketrans(_SUP, "-0123456789")
    to_sup = str.maketrans("-0123456789", _SUP)
    n = 0
    for t in fig.findobj(Text):
        s = t.get_text()
        if "$" in s or not _SUP_RE.search(s):
            continue
        new = _SUP_RE.sub(lambda m: "$\\mathregular{10^{" + m.group(1).translate(to_plain) + "}}$", s)
        need(_MATH_RE.sub(lambda m: "10" + m.group(1).translate(to_sup), new) == s, "SUPERSCRIPT_REWRITE_NOT_LOSSLESS")
        t.set_text(new)
        n += 1
    return n


# --------------------------------------------------------------------------------------------- what is drawn
def visible_texts(fig):
    from matplotlib.text import Text
    fig.canvas.draw()
    ticks, shown = set(), {}
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            span = (hi - lo) * 1e-9
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                for lab in (tick.label1, tick.label2):
                    ticks.add(id(lab))
                    if (tick.get_visible() and lab.get_visible() and lab.get_text().strip()
                            and lo - span <= tick.get_loc() <= hi + span):
                        shown[id(lab)] = lab
    for t in fig.findobj(Text):
        if id(t) not in ticks and t.get_visible() and t.get_text().strip():
            shown[id(t)] = t
    return [t for t in shown.values() if not SKIP.search(t.get_text())]


def _rgba(c):
    from matplotlib.colors import to_rgba
    return to_rgba(c)


def _lum(rgb):
    def ch(v):
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (ch(v) for v in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(fg, bg=(1, 1, 1, 1)):
    fg, bg = _rgba(fg), _rgba(bg)
    a = fg[3]
    mix = tuple(a * f + (1 - a) * b for f, b in zip(fg[:3], bg[:3]))
    hi, lo = sorted((_lum(mix), _lum(bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def _alpha_of(a):
    from matplotlib.collections import Collection
    from matplotlib.patches import Patch
    values = []
    if a.get_alpha() is not None:
        values.append(a.get_alpha())
    if isinstance(a, Collection):
        fc = a.get_facecolors()
        values += [float(c[3]) for c in fc] if len(fc) else []
    elif isinstance(a, Patch) and a.get_fill():
        values.append(_rgba(a.get_facecolor())[3])
    return min(values) if values else 1.0


def transparency(fig):
    """Visible artists drawn with partial transparency (decides whether an EPS can reproduce the figure)."""
    from matplotlib.collections import Collection
    from matplotlib.patches import Patch
    from matplotlib.text import Text
    out = {}
    for a in fig.findobj(lambda x: x.get_visible()):
        if isinstance(a, Text):
            if not SKIP.search(a.get_text()) and a.get_text().strip() and _rgba(a.get_color())[3] * (
                    1 if a.get_alpha() is None else a.get_alpha()) < 1:
                out["Text"] = out.get("Text", 0) + 1
            continue
        if isinstance(a, (Collection, Patch)) and a is not fig.patch:
            al = _alpha_of(a)
            if 0 < al < 1:
                out[type(a).__name__] = out.get(type(a).__name__, 0) + 1
    return out


def _font_file(t):
    from matplotlib import font_manager as fm
    return fm.findfont(t.get_fontproperties(), fallback_to_default=True)


def audit(fig, *, insert_width=WIDTH_IN, letters=""):
    from matplotlib import ft2font
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    errors, info = [], {}
    scale = insert_width / fig.get_figwidth()
    texts = visible_texts(fig)
    renderer = fig.canvas.get_renderer()
    px = fig.dpi / 72
    sizes, boxes, families, cmaps = {}, [], set(), {}
    min_contrast = math.inf
    for t in texts:
        pt = round(t.get_fontsize() * scale, 2)
        sizes[pt] = sizes.get(pt, 0) + 1
        if not MIN_PT - 1e-6 <= pt <= MAX_PT + 1e-6:
            errors.append(f"FONT_SIZE_OUT_OF_RANGE:{pt}")
        path = _font_file(t)
        if path not in cmaps:
            f = ft2font.FT2Font(path)
            cmaps[path] = (f.family_name, set(f.get_charmap()))
        family, cmap = cmaps[path]
        families.add(family)
        if family not in FONT_FAMILIES:
            errors.append("FONT_NOT_HELVETICA_OR_ARIAL_FAMILY")
        missing = {c for c in t.get_text() if not c.isspace() and ord(c) not in cmap}
        errors += [f"GLYPH_MISSING:U+{ord(c):04X}" for c in sorted(missing)]
        alpha = t.get_alpha() if t.get_alpha() is not None else _rgba(t.get_color())[3]
        if alpha == 0:
            errors.append("INVISIBLE_TEXT")
        bg = (1, 1, 1, 1)
        patch = t.get_bbox_patch()
        if patch is not None and patch.get_fill():
            bg = _rgba(patch.get_facecolor())
        c = contrast((*_rgba(t.get_color())[:3], alpha), bg)
        min_contrast = min(min_contrast, c)
        if c < MIN_CONTRAST:
            errors.append(f"LOW_CONTRAST:{c:.2f}")
        bb = t.get_window_extent(renderer)
        if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > fig.bbox.x1 + 0.5 or bb.y1 > fig.bbox.y1 + 0.5:
            errors.append("TEXT_CLIPPED")
        boxes.append(bb)
    overlaps = 0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            w = min(a.x1, b.x1) - max(a.x0, b.x0)
            h = min(a.y1, b.y1) - max(a.y0, b.y0)
            if w > 0.35 * px and h > 0.35 * px:
                overlaps += 1
    if overlaps:
        errors.append(f"TEXT_OVERLAP:{overlaps}")

    thin, min_lw = set(), math.inf
    for a in fig.findobj(lambda x: x.get_visible()):
        if isinstance(a, Line2D):
            ls = a.get_linestyle()
            if ls not in ("None", "none", "", " ") and a.get_linewidth() > 0 and len(a.get_xdata()):
                lw = a.get_linewidth() * scale
                min_lw = min(min_lw, lw)
                if lw < MIN_LINE_PT - 1e-9:
                    thin.add("line")
            m = a.get_marker()
            if m not in (None, "None", "none", "", " "):
                hollow = _rgba(a.get_markerfacecolor())[3] == 0 or a.get_markerfacecolor() in ("white", "w", "#ffffff")
                if (m in TICK_MARKERS or hollow) and a.get_markeredgewidth() > 0:
                    mew = a.get_markeredgewidth() * scale
                    min_lw = min(min_lw, mew)
                    if mew < MIN_LINE_PT - 1e-9:
                        thin.add("tick" if m in TICK_MARKERS else "hollow marker")
        elif isinstance(a, LineCollection):
            for lw in a.get_linewidths():
                if lw > 0:
                    min_lw = min(min_lw, lw * scale)
                    if lw * scale < MIN_LINE_PT - 1e-9:
                        thin.add("segments")
        elif isinstance(a, Patch) and a is not fig.patch and a.get_linewidth() > 0:
            if _rgba(a.get_edgecolor())[3] > 0:
                lw = a.get_linewidth() * scale
                min_lw = min(min_lw, lw)
                if lw < MIN_LINE_PT - 1e-9:
                    thin.add("edge")
    errors += [f"LINE_TOO_THIN:{k}" for k in sorted(thin)]

    legends = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    for lg in legends:
        sig = {}
        handles = getattr(lg, "legend_handles", None) or getattr(lg, "legendHandles", [])
        for h, txt in zip(handles, lg.get_texts()):
            if not isinstance(h, Line2D) or not txt.get_text().strip():
                continue
            marker = str(h.get_marker())
            filled = _rgba(h.get_markerfacecolor())[3] > 0 and h.get_markerfacecolor() not in ("white", "w")
            key = (str(h.get_linestyle()), marker, filled if marker not in ("None", "none", "") else None)
            sig.setdefault(key, set()).add(tuple(round(v, 3) for v in _rgba(h.get_color())))
        if any(len(colours) > 1 for colours in sig.values()):
            errors.append("LEGEND_COLOUR_ONLY")

    found = sorted(t.get_text()[0] for t in panel_labels(fig))
    if letters:
        if found != sorted(letters):
            errors.append("PANEL_LETTERS_NOT_AS_EXPECTED")
    info.update(width_in=round(fig.get_figwidth(), 4), height_in=round(fig.get_figheight(), 4),
                insert_width_in=insert_width, scale=round(scale, 4),
                text_sizes_pt={str(k): v for k, v in sorted(sizes.items())}, font_families=sorted(families),
                min_line_pt=None if min_lw == math.inf else round(min_lw, 3),
                min_text_contrast=None if min_contrast == math.inf else round(min_contrast, 2),
                panel_letters="".join(found), transparency=transparency(fig), text_items=len(texts))
    return {"errors": sorted(set(errors)), "info": info}


# --------------------------------------------------------------------------------------------- data identity
def _r(values):
    import numpy as np
    arr = np.asarray(values, dtype=float)
    return [None if not math.isfinite(v) else float(f"{v:.12g}") for v in arr.ravel()]


def data_fingerprint(fig):
    """SHA-256 over everything that carries data: per axes the limits, line coordinates, collection paths and
    offsets, rectangles/polygons and text marks with their positions; figure-level and legend texts by content.
    Panel letters, fonts, sizes, colours, markers and figure size are excluded (they are what JOMS restyles)."""
    from matplotlib.patches import Polygon, Rectangle
    axes = []
    for ax in fig.axes:
        items = [["lim", _r(ax.get_xlim()), _r(ax.get_ylim())]]
        items += [["line", _r(l.get_xdata()), _r(l.get_ydata())] for l in ax.get_lines()]
        for c in ax.collections:
            items.append(["coll", type(c).__name__, [_r(p.vertices) for p in c.get_paths()], _r(c.get_offsets())])
        for p in ax.patches:
            if isinstance(p, Rectangle):
                items.append(["rect", _r([p.get_x(), p.get_y(), p.get_width(), p.get_height()])])
            elif isinstance(p, Polygon):
                items.append(["poly", _r(p.get_xy())])
        items += [["text", t.get_text(), _r(t.get_position())] for t in ax.texts
                  if not is_panel_label(t) and not SKIP.search(t.get_text())]
        axes.append(items)
    figtexts = sorted(t.get_text() for t in fig.texts if not is_panel_label(t) and not SKIP.search(t.get_text()))
    legends = [[t.get_text() for t in lg.get_texts()] for lg in fig.legends]
    legends += [[t.get_text() for t in ax.get_legend().get_texts()] for ax in fig.axes if ax.get_legend()]
    blob = json.dumps([axes, figtexts, legends], sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


# --------------------------------------------------------------------------------------------- export
def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _ghostscript():
    for name in ("gs", "gswin64c", "gswin32c"):
        if shutil.which(name):
            return shutil.which(name)
    return None


def _raster(cmd, out):
    subprocess.run(cmd, check=True, capture_output=True)
    from PIL import Image
    with Image.open(out) as im:
        return im.convert("L").copy()


def verify_eps(eps, pdf, dpi=150):
    """Render EPS (Ghostscript) and PDF (Ghostscript or pdftoppm) at the same resolution and compare pixels."""
    gs = _ghostscript()
    if gs is None:
        return "EPS_NOT_VERIFIED_NO_GHOSTSCRIPT"
    import numpy as np
    with tempfile.TemporaryDirectory() as tmp:
        a = _raster([gs, "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-dEPSCrop", "-sDEVICE=pnggray", f"-r{dpi}",
                     "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4", f"-sOutputFile={tmp}/e.png", str(eps)], f"{tmp}/e.png")
        b = _raster([gs, "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pnggray", f"-r{dpi}",
                     "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4", f"-sOutputFile={tmp}/p.png", str(pdf)], f"{tmp}/p.png")
    if a.size != b.size:
        return "EPS_SIZE_DIFFERS"
    diff = np.abs(np.asarray(a, int) - np.asarray(b, int))
    return "EPS_VERIFIED" if (diff > 48).mean() < 0.002 else "EPS_PIXELS_DIFFER"


def export(fig, outdir, stem, *, dpi=DPI, title=None):
    """PDF (vector, fonts embedded, no producer/date metadata), TIFF (RGB, LZW, dpi tag) and PNG (Word insertion)
    from the same Figure; EPS only when nothing is transparent (PostScript cannot draw transparency), and kept as
    the submission EPS only after a pixel comparison with the PDF."""
    from PIL import Image
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    files, notes = {}, []
    pdf = outdir / f"{stem}.pdf"
    fig.savefig(pdf, format="pdf", bbox_inches=None,
                metadata={"Title": title or stem, "Author": None, "Subject": None, "Keywords": None,
                          "Creator": None, "Producer": None, "CreationDate": None, "ModDate": None})
    files["pdf"] = pdf
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches=None, metadata={"Software": None})
    buf.seek(0)
    with Image.open(buf) as im:
        rgba = im.convert("RGBA")
    rgb = Image.new("RGB", rgba.size, "white")
    rgb.paste(rgba, mask=rgba.split()[3])
    expected = (fig.get_figwidth() * dpi, fig.get_figheight() * dpi)
    need(all(abs(a - b) <= 1 for a, b in zip(rgb.size, expected)), "RASTER_SIZE_NOT_FINAL_SIZE_AT_DPI")
    tif, png = outdir / f"{stem}.tif", outdir / f"{stem}.png"
    rgb.save(tif, format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
    rgb.save(png, format="PNG", dpi=(dpi, dpi), optimize=True)
    files.update(tif=tif, png=png)
    if transparency(fig):
        notes.append("EPS_NOT_MADE_TRANSPARENCY_PRESENT")
    else:
        eps = outdir / f"{stem}.eps"
        fig.savefig(eps, format="eps", bbox_inches=None)
        status = verify_eps(eps, pdf)
        notes.append(status)
        if status == "EPS_VERIFIED":
            files["eps"] = eps
        else:
            hold = outdir / "eps_not_verified"
            hold.mkdir(exist_ok=True)
            eps.replace(hold / eps.name)
    meta = {}
    for kind, path in files.items():
        meta[kind] = {"file": path.name, "sha256": sha256(path), "bytes": path.stat().st_size}
        if kind in ("tif", "png"):
            with Image.open(path) as im:
                meta[kind].update(pixels=list(im.size), mode=im.mode, dpi=[round(float(v)) for v in im.info["dpi"]])
    pdffonts = shutil.which("pdffonts")
    if pdffonts:
        rows = pdffonts_rows(subprocess.run([pdffonts, str(pdf)], capture_output=True, text=True).stdout)
        meta["pdf"]["fonts_embedded"] = bool(rows) and all(r["emb"] == "yes" for r in rows)
        meta["pdf"]["font_names"] = sorted({r["name"].split("+")[-1] for r in rows})
        if not meta["pdf"]["fonts_embedded"]:
            notes.append("PDF_FONT_NOT_EMBEDDED")
        if any(not PDF_FONT_OK.match(n) for n in meta["pdf"]["font_names"]):
            notes.append("PDF_FONT_NOT_HELVETICA_OR_ARIAL_FAMILY")
    else:
        notes.append("PDF_FONTS_NOT_CHECKED_NO_PDFFONTS")      # joms_v11_check.py checks them on the laptop
    return meta, notes


def pdffonts_rows(text):
    """Rows of `pdffonts` output as {'name', 'emb'}; only the 'emb' column decides embedding. The columns are read
    from the right (... emb sub uni object-number generation), so long font names or a type with a space cannot
    shift them; the header must end with 'emb sub uni object ID'."""
    lines = text.splitlines()
    need(len(lines) >= 2 and re.search(r"\bemb\s+sub\s+uni\s+object ID\s*$", lines[0]) and lines[1].startswith("-"),
         "PDFFONTS_OUTPUT_UNREADABLE")
    rows = []
    for line in lines[2:]:
        if not line.strip():
            continue
        tok = line.split()
        need(len(tok) >= 7 and tok[-1].isdigit() and tok[-2].isdigit()
             and all(t in ("yes", "no") for t in tok[-5:-2]), "PDFFONTS_ROW_UNREADABLE")
        rows.append({"name": tok[0], "emb": tok[-5]})
    return rows


# --------------------------------------------------------------------------------------------- staged output
_STAGED = {}


def _stamp():
    return time.strftime("%Y%m%d_%H%M%S")


def _copy_new(src, dst):
    """Copy without ever replacing an existing file (exclusive create)."""
    with open(src, "rb") as a, open(dst, "xb") as b:
        shutil.copyfileobj(a, b)


def _write_new(path, text):
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)


def finish(fig, outdir, stem, *, fp_before, letters, insert_width=WIDTH_IN, extra=None):
    """Identity check, audit and export into <outdir>/<stem>_staging (codes only). Nothing becomes final here: the
    wrapper calls publish() after its last re-check of the public source. Raises on any audit error.
    extra must say explicitly whether the input was synthetic."""
    need(isinstance((extra or {}).get("synthetic"), bool), "SYNTHETIC_FLAG_MISSING")
    outdir = Path(outdir)
    fp_after = data_fingerprint(fig)
    report = audit(fig, insert_width=insert_width, letters=letters)
    if fp_after != fp_before:
        report["errors"].append("PLOTTED_DATA_CHANGED_BY_RESTYLE")
    stage = outdir / f"{stem}_staging"
    need(not stage.exists(), "STAGING_FOLDER_EXISTS")
    stage.mkdir(parents=True)
    _STAGED[stem] = {"outdir": outdir, "stage": stage, "created": [], "manifest": None}
    files, notes = ({}, []) if report["errors"] else export(fig, stage, stem)
    report["errors"] += [n for n in notes if n in ("PDF_FONT_NOT_EMBEDDED", "PDF_FONT_NOT_HELVETICA_OR_ARIAL_FAMILY")]
    manifest = {"figure": stem, "status": "STAGED", "errors": report["errors"], "audit": report["info"],
                "data_fingerprint": {"before_restyle": fp_before, "after_restyle": fp_after},
                "files": {k: v for k, v in files.items()}, "notes": notes, **(extra or {})}
    _STAGED[stem]["manifest"] = manifest
    if report["errors"]:                    # a low-resolution preview, only to see what failed; never submitted
        fig.savefig(stage / f"{stem}_FAILED_preview.png", dpi=150, bbox_inches=None)
        raise FigureCheckError("FIGURE_AUDIT_FAILED:" + ",".join(report["errors"])[:300])
    return manifest


def publish(stem, final_check):
    """Final step, only after the wrapper's last re-check passed: copy the staged files into the output folder
    (never replacing a file), then write <stem>_manifest.json with status PASS, then remove the staging folder.
    final_check names that re-check (e.g. PUBLIC_SOURCE_UNCHANGED_AFTER_RENDER, SYNTHETIC_INPUT, NO_STUDY_INPUT)."""
    st = _STAGED.get(stem)
    need(st is not None and st["manifest"] is not None and not st["manifest"]["errors"], "NOTHING_STAGED")
    need(isinstance(final_check, str) and re.fullmatch(r"[A-Z][A-Z0-9_]+", final_check), "FINAL_CHECK_NOT_NAMED")
    outdir, stage, m = st["outdir"], st["stage"], st["manifest"]
    targets = [outdir / info["file"] for info in m["files"].values()] + [outdir / f"{stem}_manifest.json"]
    need(not any(t.exists() for t in targets), "WOULD_OVERWRITE_EXISTING_FILE")
    for kind, info in m["files"].items():
        src, dst = stage / info["file"], outdir / info["file"]
        need(sha256(src) == info["sha256"], "STAGED_FILE_CHANGED")
        _copy_new(src, dst)
        st["created"].append(dst)
        need(sha256(dst) == info["sha256"], "PUBLISHED_FILE_DIFFERS")
    hold = stage / "eps_not_verified"
    if hold.is_dir():
        kept = outdir / f"{stem}_eps_not_verified"
        need(not kept.exists(), "WOULD_OVERWRITE_EXISTING_FILE")
        hold.rename(kept)
        st["created"].append(kept)
    m = dict(m, status="PASS", final_check=final_check, published=_stamp())
    _write_new(outdir / f"{stem}_manifest.json", json.dumps(m, indent=2) + "\n")
    _STAGED.pop(stem)                       # final from here on; cleaning the staging copy is best effort
    try:
        for info in m["files"].values():
            (stage / info["file"]).unlink()
        stage.rmdir()
    except OSError:
        pass
    return m


def record_failure(outdir, stem, code):
    """Status FAIL for this run (codes only): files staged or published by this run are removed (they never became
    final), a low-resolution preview is kept for inspection, and <stem>_FAILED_<time>.json is written. Files that
    existed before this run are never touched."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stamp, k = _stamp(), 0                   # one free name for the record, its preview and any kept staging folder
    while any((outdir / f"{stem}_FAILED_{stamp}{x}").exists() for x in (".json", "_preview.png", "_staging")):
        k += 1
        stamp = f"{_stamp()}_{k}"
    rec = {"figure": stem, "status": "FAIL", "errors": [code], "time": stamp, "files": {}}
    st = _STAGED.pop(stem, None)
    if st is not None:
        if st["manifest"] is not None:
            m = st["manifest"]
            rec.update(audit=m["audit"], data_fingerprint=m["data_fingerprint"], notes=m["notes"],
                       synthetic=m.get("synthetic"), source=m.get("source"))
            rec["errors"] = sorted(set(m["errors"]) | {code})
        stage = st["stage"]
        figure_files = (f"{stem}.pdf", f"{stem}.tif", f"{stem}.png", f"{stem}.eps")

        def drop(folder):          # this run's figure files only; anything else in the folder is left alone
            if folder.is_dir():
                for name in figure_files:
                    if (folder / name).is_file():
                        (folder / name).unlink()
                if not any(folder.iterdir()):
                    folder.rmdir()

        for p in st["created"]:    # published by this run but never made final (no PASS manifest)
            if p.is_dir():
                drop(p)
            elif p.is_file():
                p.unlink()
        preview = stage / f"{stem}_FAILED_preview.png"
        if preview.is_file():
            preview.rename(outdir / f"{stem}_FAILED_{stamp}_preview.png")
        drop(stage / "eps_not_verified")
        drop(stage)
        if stage.is_dir():         # something unexpected stayed; keep it under a FAILED name, never as a figure
            stage.rename(outdir / f"{stem}_FAILED_{stamp}_staging")
    path = outdir / f"{stem}_FAILED_{stamp}.json"
    _write_new(path, json.dumps(rec, indent=2) + "\n")
    return path


def error_code(exc):
    s = str(exc)
    return s if re.fullmatch(r"[A-Z][A-Z0-9_:.,+\-]*", s) else type(exc).__name__


def run_wrapper(prog, stem, out, body):
    """body() renders (through finish()), runs its last re-check and returns the name of that check; the figure is
    published only after body() returned. Prints codes only. Exit 0 = PASS, 2 = stopped (failure recorded)."""
    try:
        final_check = body()
        m = publish(stem, final_check)
    except Exception as exc:  # codes only, never values or paths
        code = error_code(exc)
        try:
            record_failure(out, stem, code)
        except Exception:
            code += "+FAILURE_RECORD_NOT_WRITTEN"
        print(f"[{prog}] status=STOPPED code={code}", file=sys.stderr)
        return 2
    print(f"{stem.upper()}_READY", m["status"], " ".join(v["file"] for v in m["files"].values()))
    return 0


def synthetic_watermark(fig):
    fig.text(.5, .5, "SYNTHETIC", ha="center", va="center", fontsize=40, color="#B91C1C", alpha=.18,
             rotation=25, fontweight="bold", zorder=1000)
    fig.text(.5, .002, "SYNTHETIC DATA - NOT STUDY RESULTS", ha="center", va="bottom", fontsize=7, color="#B91C1C")


def fresh_dir(path):
    """Output folders are never overwritten: the folder must not exist or must be empty."""
    path = Path(path)
    need(not path.exists() or (path.is_dir() and not any(path.iterdir())), "OUTPUT_FOLDER_NOT_EMPTY")
    path.mkdir(parents=True, exist_ok=True)
    return path


def new_figure_slot(outdir, stem):
    """Fig1 ... Fig5 share one output folder; a figure's own files are never overwritten. Earlier FAILED records
    (<stem>_FAILED_*) stay and do not block a new attempt; anything else of <stem> (files, manifest, a staging
    folder left by an interrupted run) does."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    taken = [p for p in outdir.iterdir() if p.name.startswith((stem + ".", stem + "_"))
             and not p.name.startswith(stem + "_FAILED_")]
    need(not taken, f"{stem.upper()}_ALREADY_IN_OUTPUT_FOLDER")
    return outdir
