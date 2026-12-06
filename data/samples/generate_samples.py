"""Generate synthetic signboard and document sample PNGs for local OCR testing.

Requires Pillow (`pip install Pillow`).
"""

from __future__ import annotations

from pathlib import Path


def generate_samples(output_dir: Path | None = None) -> list[Path]:
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Pillow is required to generate sample PNG images.") from exc

    target = output_dir or Path(__file__).resolve().parent
    target.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()

    samples = {
        "bus_departure_sample.png": (
            (15, 20, 30),
            (255, 210, 60),
            "DEPARTURES   PLAT   EXPT\n"
            "11:45 Exeter St David's  Bus  On time\n"
            "11:50 Bristol Parkway    Bus  On time\n"
            "12:30 Newton Abbot       4    On time",
        ),
        "book_page_sample.png": (
            (245, 245, 240),
            (20, 20, 20),
            "Compact Oxford English Dictionary\n"
            "Find words quickly with easy-to-use layout.\n"
            "1-year limited warranty.",
        ),
    }

    created: list[Path] = []
    for filename, (bg, fg, text) in samples.items():
        img = Image.new("RGB", (640, 240), color=bg)
        draw = ImageDraw.Draw(img)
        draw.multiline_text((24, 32), text, fill=fg, font=font, spacing=12)
        out_path = target / filename
        img.save(out_path)
        created.append(out_path)
    return created


if __name__ == "__main__":
    paths = generate_samples()
    for p in paths:
        print(f"Generated {p}")
