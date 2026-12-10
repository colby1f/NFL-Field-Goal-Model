# NFL field goal probability

A single-page app that estimates the chance an NFL field goal goes through, from distance, weather, season, and (optionally) the kicker. The model is trained on nflverse play-by-play data (2001 to 2026) and runs entirely in the browser.

## Use the app
Open `index.html` in a browser. To host it free, turn on GitHub Pages (Settings, Pages, deploy from the main branch, root folder).

## How it works
`P(make) = (1 - P(block)) x P(make | not blocked)`, both logistic regressions weighted toward recent seasons, plus a kicker adjustment that is shrunk toward the league average for kickers with little recent data. On held-out seasons (2015 to 2025) the full model scores a log loss of 0.3667 against 0.3769 for a distance-only baseline. The model runs high on kicks over 60 yards, so the app gives no estimate beyond 70.

## Retrain
```
pip install -r requirements.txt
```
Download `play_by_play_YYYY.csv.gz` for 2001 onward and `players.csv` from the [nflverse-data releases](https://github.com/nflverse/nflverse-data/releases) into `data/raw/`, then run `src/01_load.py` through `src/06_package.py` in order. Outputs go to `models/fg_model.json`.

`index.html` is maintained by hand and is the source of truth for the app. `src/07_build_html.py` was the first build step and no longer reproduces the page on its own, so it is kept for reference only. `models/test_cases.json` holds Python predictions the JavaScript was checked against.

## Data
The underlying data comes from NFL.com via nflverse. Check nflverse's terms before using this commercially. Raw data is not stored in this repo.
