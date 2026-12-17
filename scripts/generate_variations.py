"""Generate colour-preserving synthetic variations of labelled portraits with Gemini.

Source images live in one local folder; the 12-season label is read from each filename
(e.g. "Light Spring - Jaz Sinclair.png", "Unk girl 6 - Soft summer.png"). Each output is
checked against its source for skin-colour drift and marked rejected if it moved too far,
because light vs deep depends on exactly that colour.

Gemini shifts skin colour on most edits (it lightens deeper skin most), so each raw output is
saved to <out>/raw and then colour-corrected: the whole image is shifted in CIELAB until its
median skin colour matches the source. The edits only change shape, so this restores the
original colouring. Corrected images go to <out>/accepted, or <out>/rejected when the skin
cannot be matched or the hair lightness drifted. manifest.csv has one row per output, with
person_id for grouped splits. Outputs already in <out>/raw are reused without an API call.

    GEMINI_API_KEY=... uv run python scripts/generate_variations.py \
        "~/Desktop/Color Analysis Training for Black People" coloranalysisdata/synthetic/black_models
"""

import argparse
import csv
import io
import os
import re
import time
from pathlib import Path

from PIL import Image, ImageOps

from armocromia.skin import SkinMeter, match_skin

IMAGE_MODEL = os.environ.get("GEMINI_IMAGE_MODEL", "gemini-2.5-flash-image")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".avif"}

# English 12-season names -> dataset subtype labels (see armocromia.labels.SUBTYPES).
SUBTYPE_OF = {
    ("light", "spring"): "primavera/light", ("true", "spring"): "primavera/warm",
    ("warm", "spring"): "primavera/warm", ("bright", "spring"): "primavera/bright",
    ("light", "summer"): "estate/light", ("true", "summer"): "estate/cool",
    ("cool", "summer"): "estate/cool", ("soft", "summer"): "estate/soft",
    ("soft", "autumn"): "autunno/soft", ("true", "autumn"): "autunno/warm",
    ("warm", "autumn"): "autunno/warm", ("dark", "autumn"): "autunno/deep",
    ("deep", "autumn"): "autunno/deep",
    ("dark", "winter"): "inverno/deep", ("deep", "winter"): "inverno/deep",
    ("true", "winter"): "inverno/cool", ("cool", "winter"): "inverno/cool",
    ("bright", "winter"): "inverno/bright",
}
LABEL_RE = re.compile(r"\b(light|true|warm|bright|soft|cool|dark|deep)\s+(spring|summer|autumn|winter)\b", re.I)

BASE_PRESERVATION_RULE = (
    "Edit this portrait subtly and realistically while holding everything else as consistent as possible. "
    "CRITICAL CONSISTENCY RULES: Do NOT change skin tone, undertone, complexion brightness, eye color/iris hue, "
    "hair color/dye/highlights, lighting warmth or contrast, background colors, or any seasonal color analysis "
    "attributes (hue, value, chroma). Keep the person's identity and natural photographic realism."
)
VARIATIONS = [
    ("01_bigger_eyes", "Make the eyes slightly larger and more open in a natural, subtle way without changing "
                       "iris color, eye makeup colors, or skin tone."),
    ("02_bigger_lips", "Make the lips slightly fuller/bigger in a subtle, natural way while keeping the exact "
                       "same lip color, finish, and surrounding skin tone."),
    ("03_smaller_lips", "Make the lips slightly smaller/thinner in a subtle, natural way while keeping the exact "
                        "same lip color, finish, and surrounding skin tone."),
    ("04_longer_hair", "Make the hair slightly longer while preserving the exact same hair color, texture, "
                       "curl/wave pattern, and shine."),
    ("05_shorter_hair", "Make the hair slightly shorter/trimmed while preserving the exact same hair color, "
                        "texture, curl/wave pattern, and shine."),
    ("06_fuller_hair", "Make the hair slightly fuller and more voluminous while keeping the exact same hair "
                       "color, natural texture, and lighting."),
]
MANIFEST_FIELDS = ["file", "status", "person_id", "source", "label", "subtype", "variation",
                   "src_L", "src_a", "src_b", "src_ita", "raw_dL", "raw_da", "raw_db",
                   "dL", "da", "db", "hair_dL", "note"]


def parse_source(path: Path) -> tuple[str, str, str]:
    """-> (person_id, english label, dataset subtype). Person id is the filename minus the label."""
    m = LABEL_RE.search(path.stem)
    if not m:
        raise ValueError(f"no 12-season label in filename: {path.name}")
    label = f"{m.group(1).title()} {m.group(2).title()}"
    person = re.sub(r"\s+", " ", (path.stem[:m.start()] + " " + path.stem[m.end():]).replace("-", " ")).strip()
    return person, label, SUBTYPE_OF[(m.group(1).lower(), m.group(2).lower())]


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def generate(client, source_png: bytes, prompt: str, retries: int = 4) -> Image.Image:
    from google.genai import types

    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model=IMAGE_MODEL,
                contents=[types.Part.from_bytes(data=source_png, mime_type="image/png"), prompt],
                config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
            )
            for cand in response.candidates or []:
                for part in (cand.content.parts if cand.content else None) or []:
                    if part.inline_data and part.inline_data.data:
                        return Image.open(io.BytesIO(part.inline_data.data)).convert("RGB")
            reason = response.candidates[0].finish_reason if response.candidates else response.prompt_feedback
            raise RuntimeError(f"no image returned ({reason})")
        except Exception as exc:
            transient = any(s in str(exc) for s in ("429", "RESOURCE_EXHAUSTED", "500", "503", "UNAVAILABLE"))
            if not transient or attempt == retries - 1:
                raise
            time.sleep(2 ** attempt * 5)
    raise AssertionError("unreachable")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--variations", default=",".join(v for v, _ in VARIATIONS),
                    help="comma-separated variation names")
    ap.add_argument("--max-delta", type=float, default=3.0,
                    help="reject if corrected median skin L*, a* or b* is still off by more than this")
    ap.add_argument("--max-hair-delta", type=float, default=6.0,
                    help="reject if corrected median hair L* moves more than this")
    ap.add_argument("--sleep", type=float, default=1.5, help="seconds between API calls")
    ap.add_argument("--dry-run", action="store_true", help="parse labels and measure sources only")
    a = ap.parse_args()

    wanted = set(a.variations.split(","))
    variations = [(v, f"{BASE_PRESERVATION_RULE} Modification: {p}") for v, p in VARIATIONS if v in wanted]
    sources = sorted(p for p in a.source.expanduser().iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    for d in ("raw", "accepted", "rejected"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    manifest = a.out / "manifest.csv"
    done = set()
    if manifest.exists():
        done = {r["file"] for r in csv.DictReader(open(manifest)) if r["status"] in ("accepted", "rejected")}

    client = None
    if not a.dry_run:
        if not os.environ.get("GEMINI_API_KEY"):
            raise SystemExit("Set GEMINI_API_KEY.")
        from google import genai
        client = genai.Client()

    meter = SkinMeter("cpu")
    new = not manifest.exists()
    with open(manifest, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        if new:
            w.writeheader()
        for i, src in enumerate(sources, 1):
            person, label, subtype = parse_source(src)
            src_img = load_rgb(src)
            src_tone = meter(src_img)
            print(f"[{i}/{len(sources)}] {person} | {label} -> {subtype} | skin L*={src_tone.L:.1f} "
                  f"ITA={src_tone.ita:.1f}", flush=True)
            if a.dry_run:
                continue
            src_png = png_bytes(src_img)
            for name, prompt in variations:
                fname = f"{person} - {name}.png"
                if fname in done:
                    continue
                row = dict(file=fname, person_id=person, source=src.name, label=label, subtype=subtype,
                           variation=name, src_L=round(src_tone.L, 2), src_a=round(src_tone.a, 2),
                           src_b=round(src_tone.b, 2), src_ita=round(src_tone.ita, 2))
                try:
                    raw_path = a.out / "raw" / fname
                    if raw_path.exists():
                        raw = load_rgb(raw_path)
                    else:
                        raw = generate(client, src_png, prompt)
                        raw.save(raw_path)
                        time.sleep(a.sleep)
                    raw_tone = meter(raw)
                    out, tone = match_skin(raw, src_tone, meter)
                    d = [tone.L - src_tone.L, tone.a - src_tone.a, tone.b - src_tone.b]
                    hair_dL = (tone.hair_L - src_tone.hair_L
                               if tone.hair_L is not None and src_tone.hair_L is not None else None)
                    notes = []
                    if max(map(abs, d)) > a.max_delta:
                        notes.append("skin not matched")
                    if hair_dL is not None and abs(hair_dL) > a.max_hair_delta:
                        notes.append("hair lightness drifted")
                    status = "rejected" if notes else "accepted"
                    out.save(a.out / status / fname)
                    row.update(status=status, raw_dL=round(raw_tone.L - src_tone.L, 2),
                               raw_da=round(raw_tone.a - src_tone.a, 2), raw_db=round(raw_tone.b - src_tone.b, 2),
                               dL=round(d[0], 2), da=round(d[1], 2), db=round(d[2], 2),
                               hair_dL=None if hair_dL is None else round(hair_dL, 2), note="; ".join(notes))
                    print(f"    {status:8s} {name}  raw dL*={row['raw_dL']:+.1f} da*={row['raw_da']:+.1f} "
                          f"db*={row['raw_db']:+.1f} -> corrected dL*={d[0]:+.1f} da*={d[1]:+.1f} "
                          f"db*={d[2]:+.1f} hair dL*={'n/a' if hair_dL is None else f'{hair_dL:+.1f}'}",
                          flush=True)
                except Exception as exc:
                    row.update(status="failed", note=str(exc)[:200])
                    print(f"    failed   {name}: {exc}", flush=True)
                w.writerow(row)
                fh.flush()


if __name__ == "__main__":
    main()
