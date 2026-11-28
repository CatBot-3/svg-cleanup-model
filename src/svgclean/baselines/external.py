"""Baselines that call outside tools: potrace re-tracing, SVGO, Inkscape Simplify.

Each takes a list of messy Docs plus one slider value and returns a list of
outputs (SVG strings or Docs; ``None`` marks a failure, counted as invalid).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

from ..doc import Doc, _num
from ..trace import trace_doc

REPO = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------- potrace

def potrace_baseline(docs: List[Doc], opttolerance: float, resolution: int = 512,
                     alphamax: float = 1.0) -> List[Optional[Doc]]:
    """Render at high resolution, then let potrace's curve optimizer simplify.

    ``opttolerance`` is potrace's own slider: how far the joined curve may stray
    from the traced outline, in pixels of the render.
    """
    out = []
    for d in docs:
        try:
            out.append(trace_doc(d, resolution, opttolerance=opttolerance, alphamax=alphamax))
        except Exception:
            out.append(None)
    return out


# ---------------------------------------------------------------- VTracer (colour)

# simplification levels for VTracer re-tracing: higher = fewer speckles,
# fewer colours, longer minimum segments
VTRACER_LEVELS = {
    0: {"filter_speckle": 4, "color_precision": 6, "length_threshold": 4.0},
    1: {"filter_speckle": 8, "color_precision": 5, "length_threshold": 6.0},
    2: {"filter_speckle": 16, "color_precision": 4, "length_threshold": 8.0},
    3: {"filter_speckle": 32, "color_precision": 3, "length_threshold": 10.0},
}


def vtracer_baseline(docs: List[Doc], level: int, resolution: int = 512) -> List[Optional[Doc]]:
    """Colour counterpart of potrace re-tracing: render the messy input, trace it again with VTracer.

    VTracer has no single tolerance; ``level`` moves its speckle filter, colour
    precision and minimum segment length together (VTRACER_LEVELS).
    """
    from ..trace import trace_vtracer
    out = []
    for d in docs:
        try:
            out.append(trace_vtracer(d, resolution, **VTRACER_LEVELS[int(level)]))
        except Exception:
            out.append(None)
    return out


# ---------------------------------------------------------------- SVGO

def to_svg_viewbox(doc: Doc, vb: float = 24.0, decimals: int = 3) -> str:
    """Write a Doc in a small viewBox with decimals, the way icons usually ship.

    SVGO's main lossy knob is ``floatPrecision`` (digits after the point). On our
    integer 256 grid it would have nothing to round, so the input is first
    rescaled to a 24-unit viewBox, where precision 1 to 3 is a real trade-off.
    """
    k = vb / doc.grid

    def fmt(v):
        s = f"{round(v * k, decimals):.{decimals}f}".rstrip("0").rstrip(".")
        return "0" if s in ("-0", "") else s

    parts = []
    for sh in doc.shapes:
        fill = "" if sh.fill.lower() in ("#000000", "#000", "black") else f' fill="{sh.fill}"'
        if sh.kind == "circle":
            cx, cy, r = sh.params
            parts.append(f'<circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="{fmt(r)}"{fill}/>')
            continue
        if sh.kind == "rect":
            x, y, w, h = sh.params
            parts.append(f'<rect x="{fmt(x)}" y="{fmt(y)}" width="{fmt(w)}" height="{fmt(h)}"{fill}/>')
            continue
        d = []
        for c in sh.contours:
            d.append(f"M{fmt(c.start[0])} {fmt(c.start[1])}")
            segs = c.segs[:-1] if c.segs[-1].kind == "L" and c.segs[-1].end == c.start else c.segs
            for s in segs:
                d.append(("L" if s.kind == "L" else "C") + " ".join(f"{fmt(p[0])} {fmt(p[1])}" for p in s.pts))
            d.append("Z")
        rule = ' fill-rule="evenodd"' if sh.fill_rule == "evenodd" else ""
        parts.append(f'<path d="{"".join(d)}"{fill}{rule}/>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_num(vb)} {_num(vb)}">{"".join(parts)}</svg>'


def svgo_available() -> bool:
    return shutil.which("node") is not None and (REPO / "node_modules" / "svgo").exists()


def svgo_baseline(docs: List[Doc], precision: int = 2, vb: float = 24.0) -> List[Optional[str]]:
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("node not found; install Node.js and run `npm install` in the repo")
    lines = [json.dumps({"id": i, "svg": to_svg_viewbox(d, vb), "precision": precision})
             for i, d in enumerate(docs)]
    proc = subprocess.run([node, str(REPO / "tools" / "svgo_batch.mjs")], input="\n".join(lines) + "\n",
                          capture_output=True, text=True, cwd=str(REPO), encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"svgo failed: {proc.stderr[:500]}")
    out: List[Optional[str]] = [None] * len(docs)
    for line in proc.stdout.splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["id"]] = r.get("svg")
    return out


# ---------------------------------------------------------------- Inkscape

_PREFS = """<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<inkscape version="1" xmlns:sodipodi="http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd"
  xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape">
  <group id="options">
    <group id="simplifythreshold" value="{threshold}" />
  </group>
</inkscape>
"""


def inkscape_path() -> Optional[str]:
    """Inkscape's console binary: $INKSCAPE, then PATH, then the usual install folders.

    On Windows the console build is inkscape.com; inkscape.exe is the GUI one.
    """
    env = os.environ.get("INKSCAPE")
    if env and os.path.exists(env):
        return env
    for name in ("inkscape.com", "inkscape"):
        p = shutil.which(name)
        if p:
            return p
    candidates = [Path(r"C:\Program Files\Inkscape\bin\inkscape.com")]
    candidates += sorted(Path(r"F:\Inkscape").glob("**/bin/inkscape.com")) if Path(r"F:\Inkscape").exists() else []
    for p in candidates:
        if p.exists():
            return str(p)
    return None


def inkscape_baseline(docs: List[Doc], threshold: float = 0.002, workers: int = 8) -> List[Optional[str]]:
    """Inkscape's Path > Simplify (Ctrl+L) at a given threshold (Inkscape 1.2+).

    The threshold lives in Inkscape's preferences, not on the command line, so a
    throwaway profile directory holding just that preference is passed through
    INKSCAPE_PROFILE_DIR.

    Each file gets its own Inkscape process. Simplify deliberately raises its
    threshold when it is called again within half a second of the last call
    (so pressing Ctrl+L repeatedly simplifies harder), which would make files
    late in a single-process batch far more simplified than the setting says.
    Processes run ``workers`` at a time to make up for the startup cost.
    """
    exe = inkscape_path()
    if exe is None:
        raise RuntimeError("Inkscape not found: run tools/install_inkscape.ps1 or set INKSCAPE")
    # work inside the repo: the user's temp folder may have non-ASCII characters,
    # which Inkscape's action parser does not always survive
    scratch = REPO / "results" / "_inkscape_tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        tmp = Path(tmp)
        prof = tmp / "profile"
        prof.mkdir()
        (prof / "preferences.xml").write_text(_PREFS.format(threshold=threshold), encoding="utf-8")
        env = dict(os.environ, INKSCAPE_PROFILE_DIR=str(prof))

        def one(i: int) -> None:
            src, dst = tmp / f"in_{i}.svg", tmp / f"out_{i}.svg"
            src.write_text(to_svg_viewbox(docs[i], 24.0, 3), encoding="utf-8")
            actions = f"select-all:all;object-to-path;path-simplify;export-plain-svg;export-filename:{dst};export-do"
            try:
                subprocess.run([exe, f"--actions={actions}", str(src)], env=env, capture_output=True,
                               timeout=120)
            except subprocess.TimeoutExpired:
                pass

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, range(len(docs))))
        out: List[Optional[str]] = []
        for i in range(len(docs)):
            f = tmp / f"out_{i}.svg"
            out.append(f.read_text(encoding="utf-8") if f.exists() else None)
    return out
