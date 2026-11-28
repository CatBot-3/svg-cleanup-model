"""Download the clean icon and emoji sets from the npm registry and write a manifest.

Versions are pinned so the dataset is reproducible, and each tarball is checked
against the registry's sha512 integrity hash. Licenses (see README):

  material-symbols, carbon        Apache-2.0  (package LICENSE copied next to the icons)
  mdi, mingcute                   Apache-2.0  (mdi: a few icons carry their own licenses, see its LICENSE)
  fluent, phosphor, bootstrap,    MIT
  tabler-filled, octicons, heroicons
  twemoji, emojione               CC-BY-4.0   (credit required in the demo and any released data)
  fluent-emoji-flat               MIT
  fxemoji, noto                   Apache-2.0

    python scripts/fetch_icons.py                       # every set
    python scripts/fetch_icons.py --sets twemoji noto   # some sets; other rows of the manifest are kept

Families (used for leak-free splits):
* icons: icons sharing a first name token are near-duplicates (battery_1_bar ...
  battery_6_bar, user / user--admin), and every style or fill variant of an icon
  is a near-duplicate too, so all of them share one family. Different sets draw
  the same things ("home" exists in nearly every set, and Material Design Icons
  grew out of Google's), so the split is decided by the name token alone, across
  sets: every icon's ``split_key`` is "material-symbols:<token>". Using Material's
  own family string as the shared key keeps every Material icon in the split it
  had before the other sets were added, so earlier test results stay comparable.
* emoji: the emoji's name with skin-tone markers removed, shared across sets,
  so "thumbs-up" from Twemoji and from Fluent, in every skin tone, land in one
  split. Of each family's skin-tone variants only the base emoji and one tone are
  kept, since the rest differ only in skin colour and would weight people emoji
  five times over.

Emoji whose SVG uses gradients, masks, clip paths or strokes are skipped at fetch
time (v1 is solid fills only); the build's colour check catches the rest.
The set listed in HOLDOUT is marked so the build puts all of it in a separate
"test_designer" split: a designer the model never trains on.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import re
import sys
import tarfile
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SETS = {
    "material-symbols": {
        "kind": "svg-files", "domain": "icon",
        "package": "@material-symbols/svg-400", "version": "0.48.2", "license": "Apache-2.0",
        # package/<style>/<name>[-fill].svg
        "pattern": re.compile(r"^package/(outlined|rounded|sharp)/([^/]+)\.svg$"),
    },
    "carbon": {
        "kind": "svg-files", "domain": "icon",
        "package": "@carbon/icons", "version": "11.91.0", "license": "Apache-2.0",
        # only the 32 px master drawings; 16/20/24 are re-drawings of the same icons
        "pattern": re.compile(r"^package/svg/(32)/([^/]+)\.svg$"),
    },
    # added for stage A v2: more distinct clean drawings (all fill-based, MIT or Apache)
    "mdi": {"kind": "svg-files", "domain": "icon", "package": "@mdi/svg", "version": "7.4.47",
            "license": "Apache-2.0", "pattern": re.compile(r"^package/svg/(?P<name>[^/]+)\.svg$")},
    "fluent": {"kind": "svg-files", "domain": "icon", "package": "@fluentui/svg-icons", "version": "1.1.345",
               "license": "MIT",
               "pattern": re.compile(r"^package/icons/(?P<name>[^/]+)_24_(?P<style>filled|regular)\.svg$")},
    "phosphor": {"kind": "svg-files", "domain": "icon", "package": "@phosphor-icons/core", "version": "2.1.1",
                 "license": "MIT",
                 "pattern": re.compile(r"^package/assets/(?P<style>fill|regular)/(?P<name>[^/]+)\.svg$")},
    "bootstrap": {"kind": "svg-files", "domain": "icon", "package": "bootstrap-icons", "version": "1.13.2",
                  "license": "MIT", "pattern": re.compile(r"^package/icons/(?P<name>[^/]+)\.svg$")},
    "tabler-filled": {"kind": "svg-files", "domain": "icon", "package": "@tabler/icons", "version": "3.50.0",
                      "license": "MIT", "pattern": re.compile(r"^package/icons/filled/(?P<name>[^/]+)\.svg$")},
    "octicons": {"kind": "svg-files", "domain": "icon", "package": "@primer/octicons", "version": "19.42.0",
                 "license": "MIT", "pattern": re.compile(r"^package/build/svg/(?P<name>[^/]+)-24\.svg$")},
    "heroicons": {"kind": "svg-files", "domain": "icon", "package": "heroicons", "version": "2.2.0",
                  "license": "MIT", "pattern": re.compile(r"^package/24/solid/(?P<name>[^/]+)\.svg$")},
    "mingcute": {"kind": "iconify", "domain": "icon", "package": "@iconify-json/mingcute", "version": "1.2.9",
                 "license": "Apache-2.0"},
    "twemoji": {"kind": "iconify", "domain": "emoji", "package": "@iconify-json/twemoji",
                "version": "1.2.5", "license": "CC-BY-4.0"},
    "fluent-emoji-flat": {"kind": "iconify", "domain": "emoji", "package": "@iconify-json/fluent-emoji-flat",
                          "version": "1.2.6", "license": "MIT"},
    "emojione": {"kind": "iconify", "domain": "emoji", "package": "@iconify-json/emojione",
                 "version": "1.2.3", "license": "CC-BY-4.0"},
    "fxemoji": {"kind": "iconify", "domain": "emoji", "package": "@iconify-json/fxemoji",
                "version": "1.2.2", "license": "Apache-2.0"},
    "noto": {"kind": "iconify", "domain": "emoji", "package": "@iconify-json/noto",
             "version": "1.2.10", "license": "Apache-2.0"},
    # added Nov 20: more distinct emoji designs, since the 45M and 100M models both memorise
    # the ~5,200 training emoji (see README, "Stage C at 100M")
    "noto-v1": {"kind": "iconify", "domain": "emoji", "package": "@iconify-json/noto-v1",
                "version": "1.2.5", "license": "Apache-2.0"},
    "emojione-v1": {"kind": "iconify", "domain": "emoji", "package": "@iconify-json/emojione-v1",
                    "version": "1.2.3", "license": "CC-BY-SA-4.0"},
    # OpenMoji draws black outlines as strokes; picosvg turns strokes (and clip paths) into
    # filled paths first. Those outlines are machine-made offset curves, not a designer's
    # construction, so this set's clean targets are of lower quality than the others'.
    "openmoji": {"kind": "iconify", "domain": "emoji", "package": "@iconify-json/openmoji",
                 "version": "1.2.31", "license": "CC-BY-SA-4.0", "picosvg": True},
    # added Nov 27: more distinct designs for traced input. Streamline's emoji are drawn with strokes
    # (picosvg, as OpenMoji). The colour icon sets get domain "illustration", so build_dataset.py
    # traces them with VTracer like emoji; Streamline's three colour styles each come as a stroked
    # icon and a "-flat" filled one of the same design, and only the "-flat" ones are kept.
    "streamline-emojis": {"kind": "iconify", "domain": "emoji", "package": "@iconify-json/streamline-emojis",
                          "version": "1.2.4", "license": "CC-BY-4.0", "picosvg": True},
    "streamline-color": {"kind": "iconify", "domain": "illustration", "package": "@iconify-json/streamline-color",
                         "version": "1.2.2", "license": "CC-BY-4.0", "only": r"-flat$"},
    "streamline-flex-color": {"kind": "iconify", "domain": "illustration",
                              "package": "@iconify-json/streamline-flex-color", "version": "1.2.2",
                              "license": "CC-BY-4.0", "only": r"-flat$"},
    "streamline-plump-color": {"kind": "iconify", "domain": "illustration",
                               "package": "@iconify-json/streamline-plump-color", "version": "1.2.2",
                               "license": "CC-BY-4.0", "only": r"-flat$"},
    "streamline-ultimate-color": {"kind": "iconify", "domain": "illustration",
                                  "package": "@iconify-json/streamline-ultimate-color", "version": "1.2.2",
                                  "license": "CC-BY-4.0", "picosvg": True},
    "marketeq": {"kind": "iconify", "domain": "illustration", "package": "@iconify-json/marketeq",
                 "version": "1.2.2", "license": "MIT", "picosvg": True},
    "flat-color-icons": {"kind": "iconify", "domain": "illustration", "package": "@iconify-json/flat-color-icons",
                         "version": "1.2.3", "license": "MIT"},
}
HOLDOUT = "fxemoji"  # Firefox OS emoji: a distinct style, never trained on

# "-medium-dark-skin-tone" (Twemoji, EmojiOne, Noto) or a bare trailing "-medium-dark" (Fluent);
# the "-skin-tone" part is required for the former so "traffic-light" stays itself
_TONE = re.compile(r"-(?:medium-light|medium-dark|light|medium|dark)-skin-tone(?=-|$)")
_TONE_FLUENT = re.compile(r"-(?:medium-light|medium-dark|light|medium|dark)$")
_UNSUPPORTED = re.compile(r"Gradient|<mask\b|<clipPath\b|stroke=\"(?!none)|stroke-width|<image\b|<text\b")


SPLIT_NS = "material-symbols"  # shared split namespace for every icon set (see module docstring)
_FILL_SUFFIX = re.compile(r"-(fill|line|filled|regular)$")


def icon_base(name: str) -> tuple:
    """(name without a fill/line style suffix, that suffix)."""
    m = _FILL_SUFFIX.search(name)
    return (name[:m.start()], m.group(1)) if m else (name, "")


def family_of(name: str) -> str:
    base = name.split("--")[0]
    tok = re.split(r"[-_]", base)[0].lower()
    return "numeric" if tok[:1].isdigit() else tok


def emoji_base(set_name: str, name: str):
    """(base name without skin tone, has_tone)."""
    if set_name == "fluent-emoji-flat":
        # only a tone if the toneless name also exists; the caller checks that
        base = _TONE_FLUENT.sub("", name)
    else:
        base = _TONE.sub("", name)
    return base, base != name


def _download(pkg: str, ver: str) -> bytes:
    meta_url = f"https://registry.npmjs.org/{pkg.replace('/', '%2F')}/{ver}"
    with urllib.request.urlopen(meta_url, timeout=60) as r:
        meta = json.load(r)
    url, integrity = meta["dist"]["tarball"], meta["dist"]["integrity"]
    print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=300) as r:
        blob = r.read()
    algo, b64 = integrity.split("-", 1)
    if base64.b64encode(hashlib.new(algo, blob).digest()).decode() != b64:
        sys.exit(f"{pkg}: integrity check failed")
    return blob


def fetch_svg_files(set_name: str, cfg: dict, out_dir: Path) -> list:
    blob = _download(cfg["package"], cfg["version"])
    rows = []
    dest = out_dir / set_name
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        for m in tf.getmembers():
            if m.name == "package/LICENSE":
                (dest / "LICENSE").write_bytes(tf.extractfile(m).read())
                continue
            mt = cfg["pattern"].match(m.name)
            if not mt or not m.isfile():
                continue
            g = mt.groupdict()
            if "name" in g:
                stem, style = g["name"], g.get("style") or ""
            else:  # material-symbols / carbon: (style, stem)
                style, stem = mt.group(1), mt.group(2)
            name, variant = icon_base(stem)
            data = tf.extractfile(m).read()
            # icons are monochrome; currentColor would otherwise render as nothing
            data = data.replace(b"currentColor", b"#000000")
            rel = Path(set_name) / style / f"{stem}.svg" if style else Path(set_name) / f"{stem}.svg"
            (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            (out_dir / rel).write_bytes(data)
            fam = family_of(name)
            rows.append({
                "id": f"{set_name}/{style}/{stem}" if style else f"{set_name}/{stem}",
                "set": set_name, "domain": cfg["domain"], "style": style, "name": name, "variant": variant,
                "family": f"{set_name}:{fam}", "split_key": f"{SPLIT_NS}:{fam}",
                "path": rel.as_posix(), "license": cfg["license"],
                "source": f"{cfg['package']}@{cfg['version']}",
            })
    return rows


def _to_fills(ic: dict, W: int, H: int):
    """An Iconify icon with strokes and clip paths turned into filled paths (picosvg), or None."""
    from picosvg.svg import SVG  # only needed for sets marked "picosvg"
    w, h = ic.get("width", W), ic.get("height", H)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{ic.get("left", 0)} {ic.get("top", 0)} {w} {h}">'
           f'{ic["body"]}</svg>')
    try:
        pico = SVG.fromstring(svg).topicosvg().tostring(pretty_print=False)
    except Exception:
        return None
    body = re.sub(r"^<svg[^>]*>|</svg>\s*$", "", pico.strip())
    vb = re.search(r'viewBox="([^"]+)"', pico)
    left, top, w, h = (float(v) for v in vb.group(1).split()) if vb else (0, 0, w, h)
    return {"body": body, "left": left, "top": top, "width": w, "height": h}


def fetch_iconify(set_name: str, cfg: dict, out_dir: Path) -> list:
    blob = _download(cfg["package"], cfg["version"])
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        data = json.load(tf.extractfile("package/icons.json"))
    W, H = data.get("width", 16), data.get("height", 16)
    names = set(data["icons"])
    skipped = 0
    if cfg["domain"] == "icon":  # an icon set packaged for Iconify (MingCute)
        rows = []
        (out_dir / set_name).mkdir(parents=True, exist_ok=True)
        for name, ic in sorted(data["icons"].items()):
            if _UNSUPPORTED.search(ic["body"]):
                skipped += 1
                continue
            w, h = ic.get("width", W), ic.get("height", H)
            body = ic["body"].replace("currentColor", "#000000")
            svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{ic.get("left", 0)} {ic.get("top", 0)} {w} {h}">{body}</svg>'
            rel = Path(set_name) / f"{name}.svg"
            (out_dir / rel).write_text(svg, encoding="utf-8")
            base, variant = icon_base(name)
            fam = family_of(base)
            rows.append({"id": f"{set_name}/{name}", "set": set_name, "domain": "icon", "style": variant,
                         "name": base, "variant": variant, "family": f"{set_name}:{fam}",
                         "split_key": f"{SPLIT_NS}:{fam}", "path": rel.as_posix(), "license": cfg["license"],
                         "source": f"{cfg['package']}@{cfg['version']}"})
        print(f"[{set_name}] skipped {skipped} with gradients/masks/strokes")
        return rows
    if cfg["domain"] == "illustration":  # a colour icon set, traced like emoji; one design per name
        rows = []
        (out_dir / set_name).mkdir(parents=True, exist_ok=True)
        only = re.compile(cfg["only"]) if cfg.get("only") else None
        for name, ic in sorted(data["icons"].items()):
            if only and not only.search(name):
                continue
            if cfg.get("picosvg"):
                ic = _to_fills(ic, W, H)
                if ic is None:
                    skipped += 1
                    continue
            if _UNSUPPORTED.search(ic["body"]) or "currentColor" in ic["body"]:
                skipped += 1
                continue
            w, h = ic.get("width", W), ic.get("height", H)
            svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{ic.get("left", 0)} {ic.get("top", 0)} {w} {h}">{ic["body"]}</svg>'
            rel = Path(set_name) / f"{name}.svg"
            (out_dir / rel).write_text(svg, encoding="utf-8")
            base = re.sub(r"-flat$", "", name)
            rows.append({"id": f"{set_name}/{name}", "set": set_name, "domain": "illustration", "style": "",
                         "name": base, "variant": "", "family": f"{set_name}:{base}", "path": rel.as_posix(),
                         "license": cfg["license"], "source": f"{cfg['package']}@{cfg['version']}",
                         "holdout": False})
        print(f"[{set_name}] skipped {skipped} with gradients/masks/strokes; kept {len(rows)} of {len(data['icons'])}")
        return rows
    by_family = defaultdict(list)
    for name, ic in data["icons"].items():
        if cfg.get("picosvg"):
            ic = _to_fills(ic, W, H)
            if ic is None:
                skipped += 1
                continue
        if _UNSUPPORTED.search(ic["body"]):
            skipped += 1
            continue
        base, toned = emoji_base(set_name, name)
        if toned and base not in names and set_name == "fluent-emoji-flat":
            base, toned = name, False  # not a tone variant after all
        by_family[base].append((name, ic, toned))
    rows = []
    dest = out_dir / set_name
    dest.mkdir(parents=True, exist_ok=True)
    for base, items in sorted(by_family.items()):
        items.sort(key=lambda t: t[0])
        plain = [t for t in items if not t[2]]
        toned = [t for t in items if t[2]]
        keep = plain[:1] if plain else []
        if toned:  # one tone variant, picked by hash so the choice is stable
            keep.append(toned[int(hashlib.sha1(base.encode()).hexdigest(), 16) % len(toned)])
        for name, ic, is_toned in keep:
            w, h = ic.get("width", W), ic.get("height", H)
            svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{ic.get("left", 0)} {ic.get("top", 0)} {w} {h}">{ic["body"]}</svg>'
            rel = Path(set_name) / f"{name}.svg"
            (out_dir / rel).write_text(svg, encoding="utf-8")
            rows.append({
                "id": f"{set_name}/{name}", "set": set_name, "domain": "emoji", "style": "",
                "name": name, "variant": "tone" if is_toned else "",
                "family": f"emoji:{base}", "path": rel.as_posix(), "license": cfg["license"],
                "source": f"{cfg['package']}@{cfg['version']}",
                "holdout": set_name == HOLDOUT,
            })
    print(f"[{set_name}] skipped {skipped} with gradients/masks/strokes; "
          f"kept {len(rows)} of {len(data['icons'])} after folding skin tones")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--sets", nargs="*", default=list(SETS))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.jsonl"
    rows = []
    if manifest.exists():  # keep rows of sets not fetched this time
        rows = [r for r in (json.loads(l) for l in open(manifest, encoding="utf-8"))
                if r["set"] not in args.sets]
        for r in rows:
            r.setdefault("domain", "icon")
    for s in args.sets:
        cfg = SETS[s]
        new = fetch_svg_files(s, cfg, out) if cfg["kind"] == "svg-files" else fetch_iconify(s, cfg, out)
        print(f"[{s}] {len(new)} files, {len({r['family'] for r in new})} families")
        rows += new
    with open(manifest, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows to {manifest}")


if __name__ == "__main__":
    main()
