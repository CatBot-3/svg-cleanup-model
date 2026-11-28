"""Rule-based cleanup baselines, each with the slider that trades fidelity for simplicity."""
from .rdp_schneider import simplify_doc
from .external import (VTRACER_LEVELS, inkscape_baseline, inkscape_path, potrace_baseline,
                       svgo_available, svgo_baseline, to_svg_viewbox, vtracer_baseline)

# name -> (slider name, slider values swept for the fidelity-simplicity curves)
SWEEPS = {
    "rdp_schneider": ("tol", [0.25, 0.5, 1.0, 2.0, 4.0]),
    "potrace": ("opttolerance", [0.2, 0.5, 1.0, 2.0]),  # monochrome: icons only
    "vtracer": ("level", sorted(VTRACER_LEVELS)),       # colour re-tracing: emoji
    "svgo": ("precision", [3, 2, 1]),
    # Inkscape's default is 0.002; at 0.05 IoU falls to ~0.6 on test icons
    "inkscape": ("threshold", [0.0005, 0.001, 0.002, 0.005, 0.01]),
}


def run_baseline(name, value, docs):
    """Run one baseline on normalized Docs and return normalized Docs (None where it failed).

    Tools that return SVG text (SVGO, Inkscape) are normalized back onto the grid,
    keeping strokes, so their outputs compare like for like with everything else.
    """
    from ..normalize import normalize

    if name == "identity":
        return list(docs)
    if name == "rdp_schneider":
        outs = [simplify_doc(d, tol=value) for d in docs]
    elif name == "potrace":
        outs = potrace_baseline(docs, opttolerance=value)
    elif name == "vtracer":
        outs = vtracer_baseline(docs, level=int(value))
    elif name == "svgo":
        outs = svgo_baseline(docs, precision=int(value))
    elif name == "inkscape":
        outs = inkscape_baseline(docs, threshold=value)
    else:
        raise KeyError(name)
    res = []
    for o in outs:
        if isinstance(o, str):
            try:
                o = normalize(o, skip_strokes=False)
            except Exception:
                o = None
        res.append(o)
    return res
