# histopipe

An Emacs package that runs the HistoPrep/HistoEncoder pipeline (whole-slide
images → tiles → features → clusters → views) as background processes, plus
two standalone Python graders.  `histopipe.texi` (C-h R histopipe) explains
how it works for users; read its *How it works* chapter first.

## Layout

| Path | What it is |
|------|------------|
| `histopipe.el` | The whole package, one file.  Short Python scripts live inside it as `defconst` strings (`histopipe--*-script`). |
| `histopipe.texi` | The manual.  `histopipe.info` and `dir` are built from it; commit them too, so C-h R works without makeinfo. |
| `README.md` | The GitHub page; covers the same ground as the manual, shorter. |
| `Makefile` | `make` rebuilds `histopipe.info` and `dir`. |
| `gleason/gleason.py` | Gleason classifier on `features.parquet`.  Run by hand, not from Emacs. |
| `pnd/pnd_predict.py` | PANDA 1st-place ensemble; reads slide images itself, uses no histopipe output.  Run by `histopipe-pnd-*`. |
| `test/histopipe-test.el` | ERT tests.  `test/w/` holds fixtures and a stub venv. |

## Commands

```sh
# tests (Linux/macOS; the stubs are shell scripts)
emacs -Q --batch -L . -l test/histopipe-test.el -f ert-run-tests-batch-and-exit
# must byte-compile with no warnings; delete the .elc afterwards
emacs -Q --batch -L . --eval '(byte-compile-file "histopipe.el")'; rm -f histopipe.elc
# after editing histopipe.texi
make
```

Two tests (`histopipe-csv`, `histopipe-views-and-names`) skip unless
`HISTOPIPE_POLARS_VENVS` etc. are set; see the end of the README.

## How the code works

- **A run is a queue** (`histopipe--queue`) started by `histopipe-run-steps`.
  An item is a step symbol (`tile`, `extract`, `cluster`) or
  `(NAME FUNCTION OPTIONAL)`.  `histopipe--next` pops one and asks
  `histopipe--command` for it.
- **A step's command is built when the step starts**, not when it is queued.
  It returns `(DESCRIPTION . ARGV)`, a string (skipped, logged, next step),
  or signals `user-error` (the queue stops).  Skip decisions come from file
  presence: the files in the tiles folder are the only state.
- Only the first step starts synchronously.  A `let` around
  `histopipe-run-steps` binds options for the first step's command only; later
  steps run after the `let` has ended.  Capture values in closures instead.
- A command may push follow-up items onto `histopipe--queue` (the cluster
  steps queue view steps this way).  View steps are OPTIONAL: a failure
  doesn't stop the queue.
- `histopipe--overwrite` is set per run (prefix args) and read by the
  command builders.

### Clusters

- **Shared clusters** (`clusters.parquet`) are fitted once; the centres go to
  `tiles/cluster_model.npz` + `cluster_model.json`.  Later runs only
  *assign* slides without clusters to the nearest centre.  Mode choice
  (fit / adopt / assign) is in `histopipe--cluster-command`.  Never refit
  implicitly: refitting renumbers clusters, which breaks `cluster_names.csv`
  and anything keyed by cluster number.  Only `histopipe-cluster` (C-c h c),
  or a missing `n_clusters=K` column in the model, refits.
- **adopt** turns pre-model HistoEncoder clusters into a model (centre = mean
  features of each cluster) without rewriting any `clusters.parquet`.
- The Elisp and Python sides each compute the target slides
  (`--missing` / `--all` / names).  Keep the two rules identical, including
  what counts as a slide folder (`tiles/` subfolder + `features.parquet`).
- **Own clusters** (`slide_clusters.parquet`, `slide_cluster_views/`) are
  per slide, are never named, and must never touch the shared files.

## Rules

- **Python inside Elisp strings** runs with the venv's `python -c`.  It must
  work with old (0.16) and new polars: no `groupby`/`group_by`; use
  `read_parquet`, `select`, `with_columns([...])`, `to_list`, `to_numpy`.
  Escape `"` as `\"`; prefer single quotes in the Python.
  scikit-learn ≥ 1.2 comes with histoencoder; nothing else may be assumed.
- **Windows is supported**: no symlinks; run Python tools through
  `python -c` rather than `.exe` launchers (click expands globs there);
  avoid one argument per slide where the list can be long (the command line
  is limited to 32K); `histopipe--executable` finds `Scripts/` or `bin/`.
- **Emacs 27.1** is the minimum.  Use `when-let*`, not `when-let`
  (obsolete in 31).  Docstrings stay under 80 columns.
- **A new key or command goes in every place that lists keys**: the keymap,
  `histopipe--status-keys` (the summary above the slide list), the mode
  docstring, the README tables, and `histopipe.texi` (tables plus
  `@kindex`/`@findex`/`@vindex`).  Then run `make`.
- **A new column in the slide list** shifts the column regexes in the
  `histopipe-status-lists` and `histopipe-pnd` tests.
- **Behaviour changes are documented in three places**: docstrings and the
  Commentary in `histopipe.el`, `README.md`, and `histopipe.texi`.
- Prose is plain and short: what a thing does and its key.  Keys are written
  `C-c h x` (the prefix users bind `histopipe-command-map` to).

## Tests

- `test/w/venv/bin/` holds stand-ins for `HistoEncoder`, `kaggle` and
  `python`.  The `python` stub routes `-c` scripts by their content: a
  script containing `cluster_model.npz` goes to `test/w/venv/fake_cluster.py
  shared`, one containing `fit_predict` to `fake_cluster.py own`, and
  anything else to the system `python3` with `test/w/venv/lib` (stub
  `histoprep` and `histoencoder` modules) on `PYTHONPATH`.  If a new
  embedded script would match those strings, change the routing.
- Stubs log their calls to `$LOGF` (`test/w/log`); tests assert on it with
  `log-calls` and on the `*histopipe*` buffer with `log-text`.
- Each test's scratch tiles folder must be listed in `.gitignore`.  Some
  tests reuse `test/w/tiles` from `histopipe-full-run`, so test order
  matters there.
- The stubs can't check the real Python.  After changing an embedded script,
  run it with a real venv on a **scratch copy** of a few slide folders in
  `/tmp`, never on a real tiles folder: its files are hard to recreate, and
  other analyses depend on its cluster numbers.

## Git

Its own repository (GitHub `n0w1ht/histopipe`), separate from any Emacs
configuration that loads it.  Commit or push only when asked.
