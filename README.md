# AI-Enabled Location Data Exposure (v1)

Code for my master's thesis. The project tests whether an AI can estimate where a person is
from three public sources, even after the obvious location data is removed:

1. Photo metadata (EXIF)
2. The text of social-media posts
3. The times at which the person posts

The output is a Privacy Risk Score from 0 to 100. This is a research study of what public
data reveals. It is not a tool for tracking anyone.

## Scripts (run in this order)

| Order | Script | What it does |
|---|---|---|
| 1 | exif_extractor.py | Reads date, device and GPS from photo files |
| 2 | inspect_geotext.py | Shows the first rows of the tweet file |
| 3 | build_test_users.py | Builds the test users and the answer key |
| 4 | ai_text_inference.py | Asks an AI to guess each user's city from the tweets |
| 5 | posting_time_analysis.py | Estimates a time zone from posting times |
| 6 | risk_score.py | Computes the Privacy Risk Score |
| 7 | experiments_and_charts.py | Compares with baselines and draws the charts |
| 8 | build_three_source_users.py | Pairs tweet users with photo records from the same region |
| 9 | three_source_analysis.py | Compares the sources and the three photo conditions |

## Folders

- data: input data (GeoText tweets, photo metadata records)
- photos: test photos for the EXIF reader
- results: first small test run (30 users), used to check that the programs work
- results100: final text and timing experiment (100 users, 99 scored)
- results_3src: three-source experiment (60 simulated users: GeoText tweets paired with DoxBench photo records)

## Requirements

Python 3, pandas, NumPy, scikit-learn, SciPy, Pillow, Matplotlib, seaborn.

Script 4 needs an AI model. This project used the free Google Gemini tier. Set the key as an
environment variable (never write it in the code):

    GEMINI_API_KEY=your_key_here

## Data

GeoText (tweets, one week of 2010), YFCC100M and DoxBench (photo metadata). See Chapter 4 of
the thesis for details and licenses.

## Author

Fatima Shokor, master's thesis, supervised by Dr. Fadi Yamout.
