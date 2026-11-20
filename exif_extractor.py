"""
Step 1 - EXIF extraction (image source).

Reads every JPEG in a folder and writes exif_results.csv with:
image_id, has_gps, latitude, longitude, timestamp, camera_make, camera_model

If a photo has no GPS data, the row is still written with has_gps = False.
This is expected: the project tests what the system can do without EXIF.

Usage:
    python 01_exif_extractor.py <photos_folder> [output_csv]
"""
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

GPS_IFD = 0x8825          # pointer to the GPS block inside EXIF
DATETIME_ORIGINAL = 0x9003
MAKE, MODEL = 0x010F, 0x0110


def to_decimal(dms, ref):
    """Convert (degrees, minutes, seconds) + N/S/E/W to a decimal degree."""
    degrees, minutes, seconds = (float(x) for x in dms)
    value = degrees + minutes / 60 + seconds / 3600
    return -value if ref in ("S", "W") else value


def read_exif(path):
    row = {"image_id": path.stem, "has_gps": False, "latitude": None,
           "longitude": None, "timestamp": None, "camera_make": None,
           "camera_model": None}
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            row["camera_make"] = exif.get(MAKE)
            row["camera_model"] = exif.get(MODEL)
            sub = exif.get_ifd(0x8769)            # Exif sub-block
            row["timestamp"] = sub.get(DATETIME_ORIGINAL) or exif.get(0x0132)
            gps = exif.get_ifd(GPS_IFD)
            if gps and 2 in gps and 4 in gps:
                row["latitude"] = to_decimal(gps[2], gps.get(1, "N"))
                row["longitude"] = to_decimal(gps[4], gps.get(3, "E"))
                row["has_gps"] = True
    except Exception as err:                       # unreadable file
        row["timestamp"] = f"ERROR: {err}"
    return row


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0 if len(sys.argv) > 1 else 1)
    folder = Path(sys.argv[1])
    out = sys.argv[2] if len(sys.argv) > 2 else "exif_results.csv"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in folder.iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg"))
    rows = [read_exif(p) for p in files]
    pd.DataFrame(rows).to_csv(out, index=False)
    with_gps = sum(r["has_gps"] for r in rows)
    print(f"{len(rows)} photos read, {with_gps} with GPS -> {out}")


if __name__ == "__main__":
    main()