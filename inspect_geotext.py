"""
Step 2a - Look inside the GeoText download before writing any other code.

Download GeoText.2010-10-12.tgz from https://www.cs.cmu.edu/~ark/GeoText ,
unpack it, then run:
    python 02_inspect_geotext.py path/to/full_text.txt

It prints the first rows and the number of tab-separated fields, so you can
see whether each message has a timestamp. The README says only that the file
holds 'all messages and meta information, in tab-separated fields'.
"""
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "full_text.txt"
with open(path, encoding="utf-8", errors="replace") as f:
    for i, line in enumerate(f):
        parts = line.rstrip("\n").split("\t")
        print(f"--- row {i + 1}: {len(parts)} fields")
        for j, value in enumerate(parts):
            print(f"  [{j}] {value[:100]}")
        if i >= 2:
            break