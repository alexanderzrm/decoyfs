# DecoyFS graphical interface

A point-and-click version of the library for people who do not program (for example clinicians or biologists with a table of
measurements and a class to predict). It runs in the web browser, but **on your own computer**: the file you load is not
uploaded anywhere.

## Install

**Windows, no programming (recommended).**
1. Download the DecoyFS folder (or the ZIP from the project page) and unzip it.
2. Double-click `installers\windows\install_decoyfs_gui.bat`. It installs Python if it is missing, creates a private environment,
   installs DecoyFS and puts a **DecoyFS** shortcut on the desktop. Administrator rights are not needed; it takes several
   minutes the first time because of the downloads.
3. Double-click the **DecoyFS** shortcut. A black window opens (keep it open) and the browser shows the interface.

**With Python already installed.**
```bash
pip install "decoyfs[gui]"
decoyfs-gui
```

**With R.** See `R/decoyfsr/README.md`; `decoy_gui()` starts the same interface.

## Using it

1. **Data.** Load a CSV, TSV, Excel or Parquet file with one row per sample.
2. **Outcome and variables.** Choose the column to predict and the columns to leave out (identifiers, dates, free text, and anything
   measured after the outcome). The program shows the number of samples, variables and classes, and warns about small samples,
   more variables than samples, many missing values, identifier-like columns and variables that separate the classes almost
   perfectly (possible information leak).
3. **Methods.** Every module (preset, ranking methods, decoy controls, comparison strategies, classifiers) is a card with the options
   on the left and, on the right, a short explanation and an example picture of the method selected in the list. Pick how strict
   the selection is: *strict* (every ranking method must confirm a variable), *balanced* (at least half; the reference setting) or
   *exploratory* (any method). Tick one or more classifiers; each is evaluated on the same folds.
4. **Run, then read the results** in six sections: Overview, Performance, Curves and errors, Features, Tables and Methods text.
   Charts zoom to the range of the data so that small differences are visible, are interactive (hover, zoom, legend toggles) and
   each has a *Download this chart* button (HTML, PNG or SVG).
5. **Download.** Choose which feature set you want (the DecoyFS selection, a custom number of ranker votes, or the subset of any
   compared strategy), whether to keep your original columns or the encoded numeric matrix, and optional extra columns such as an
   identifier. Download that dataset as CSV or Excel. Or build a ZIP package with the final dataset, the tables you tick, the
   charts you tick (in the formats you choose), `config.json` and a methods paragraph, so that the analysis can be reproduced from
   Python or R.

**Light and dark mode.** Top-right menu (⋮) → Settings → Theme.

PNG and SVG chart files need the `kaleido` package (installed with the `gui` extra) and a Chrome or Chromium browser on the
computer; without them the interface offers HTML charts and the camera button in each chart's toolbar.

Text and categorical variables are converted automatically: two-level variables become 0/1, variables with 3 to 12 levels are
expanded into one column per level (the result is reported per original variable), and variables with more levels are left out
unless you choose ordinal coding. Missing values are imputed inside the method.

## How to read the output

- The accuracy figures in the comparison table are **out-of-sample**: the selection is repeated inside every training fold.
- The final list of variables is chosen on all the data. Accuracy computed on the same data with that list would be optimistic; do not use it.
- The estimated share of decoys among the selected variables is an empirical estimate, not a formal false-discovery guarantee.
- Selected variables are statistical associations, not causes. With fewer than about 100 samples the selection is unstable.
- The result is a preliminary analysis. An independent validation cohort is still needed before any clinical claim.

## Limits

Classification only (two or more classes); tables up to a few hundred thousand cells run comfortably on a laptop. Larger tables
work but take longer; reduce the number of ranking methods or repetitions.
