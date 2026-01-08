#!/usr/bin/env python3
import sys, io, math, argparse
import numpy as np
import fitz                               # PyMuPDF
from PIL import Image, ImageEnhance

def luminance95(img):
    """Return the 95th percentile luminance (0..255) of an RGB PIL image."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    # ITU-R BT.601 luma approximation
    y = (0.299*arr[...,0] + 0.587*arr[...,1] + 0.114*arr[...,2]).astype(np.float32)
    return float(np.percentile(y, 95))

def choose_factor(p95, target, minf=1.00, maxf=1.60):
    """
    Compute a brightness factor so that p95*factor ≈ target.
    Clamp to [minf, maxf] and avoid <1 (no darkening).
    """
    if p95 <= 1:            # completely dark page or failure; avoid divide-by-zero
        return min(maxf, 1.30)
    raw = target / p95
    return max(minf, min(maxf, float(raw)))

def process_pdf(in_path, out_path, dpi=150, target=246, maxf=1.60, minf=1.00):
    doc = fitz.open(in_path)
    out = fitz.open()
    matrix = fitz.Matrix(dpi/72.0, dpi/72.0)

    n = doc.page_count
    for i, page in enumerate(doc, start=1):
        # Render to RGB pixmap (no alpha)
        pix = page.get_pixmap(matrix=matrix, colorspace=fitz.csRGB, alpha=False)
        img = Image.open(io.BytesIO(pix.tobytes("png")))

        # Measure page background brightness
        p95 = luminance95(img)

        # Pick a page-specific factor
        factor = choose_factor(p95, target=target, minf=minf, maxf=maxf)

        # Apply brightness (linear scale, preserves color)
        if factor != 1.0:
            img = ImageEnhance.Brightness(img).enhance(factor)

        # Reinsert into output PDF at native page size
        rect = page.rect
        newpage = out.new_page(width=rect.width, height=rect.height)
        buf = io.BytesIO()
        # PNG is lossless; switch to JPEG if size is a concern
        img.save(buf, format="PNG", optimize=True)
        newpage.insert_image(rect, stream=buf.getvalue())
        print(f"[{i}/{n}] p95={p95:.1f} -> factor={factor:.3f}")

    # Save compactly
    out.save(out_path, deflate=True, garbage=3)
    out.close(); doc.close()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Auto-brighten a scanned/color PDF by whitening page backgrounds while preserving color.")
    ap.add_argument("input", help="Input PDF")
    ap.add_argument("output", help="Output PDF")
    ap.add_argument("--dpi", type=int, default=150, help="Render DPI (higher = better, slower). Default 150")
    ap.add_argument("--target", type=int, default=246, help="Target 95th-percentile luminance (0..255). Default 246 (~near-white)")
    ap.add_argument("--max-factor", type=float, default=1.60, help="Maximum brighten factor. Default 1.60")
    ap.add_argument("--min-factor", type=float, default=1.00, help="Minimum factor (no darkening). Default 1.00")
    args = ap.parse_args()
    process_pdf(args.input, args.output, dpi=args.dpi, target=args.target, maxf=args.max_factor, minf=args.min_factor)
