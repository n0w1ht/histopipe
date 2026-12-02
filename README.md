# histopipe — HistoEncoder slide-to-clusters pipeline for Emacs

histopipe runs the whole [HistoEncoder](https://github.com/jopo666/HistoEncoder) workflow from Emacs. It turns whole-slide images into groups of tiles that look alike, and shows you what each group contains:

1. **Download** prostate slides and their label masks from the [PANDA](https://www.kaggle.com/c/prostate-cancer-grade-assessment) Kaggle competition.
2. **Tile**: HistoPrep cuts each slide into small tile images of tissue.
3. **Extract**: HistoEncoder turns every tile into a feature vector.
4. **Cluster**: k-means groups the tiles of all slides into shared clusters of similar tissue. Each slide can also be clustered on its own.
5. **View and name**: for each slide, histopipe draws example tiles from every cluster and colours the slide thumbnail by cluster. You give each cluster a name, such as "stroma" or "tumour glands".

Every step runs in the background, and its output appears in the `*histopipe*` buffer. Each step only does the work that is still missing, so you can add slides or stop halfway and simply run it again.

HistoEncoder is a research tool. Clusters group tiles that *look* alike; they are not diagnoses or Gleason grades.

The full manual, including a simple explanation of how histopipe works, is `histopipe.texi`. In Emacs, read it with `C-h R histopipe` once the folder is on `Info-additional-directory-list` (see [Installation](#installation)). Run `make` to rebuild `histopipe.info` after editing it.

---

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Folders and files](#folders-and-files)
- [Downloading slides from Kaggle](#downloading-slides-from-kaggle)
- [Running the pipeline](#running-the-pipeline)
- [The slide list](#the-slide-list)
- [Cluster views](#cluster-views)
- [Naming clusters](#naming-clusters)
- [Parquet to CSV](#parquet-to-csv)
- [Gleason classifier](#gleason-classifier)
- [Key reference](#key-reference)
- [Customization](#customization)
- [Running without a GPU](#running-without-a-gpu)
- [Troubleshooting](#troubleshooting)
- [Running the tests](#running-the-tests)
- [License](#license)

---

## Requirements

- **Emacs 27.1** or newer.
- **Python 3.11** in a virtual environment (venv). Python 3.12 and newer cannot install HistoEncoder, because it needs torchvision 0.15.
- In that venv:
  - **PyTorch 2.0.1 and torchvision 0.15.2**, installed first.
  - **histoencoder**, which brings HistoPrep, polars, scikit-learn and Pillow with it.
  - **kaggle**, only if you download slides with histopipe.

Set up the venv on Windows like this (in Command Prompt, from your working folder):

```bat
py -3.11 -m venv histo-env
histo-env\Scripts\activate

rem No NVIDIA GPU:
pip install torch==2.0.1 torchvision==0.15.2
rem NVIDIA GPU instead:
rem pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118

pip install histoencoder kaggle
python -c "import histoencoder.functional as F; print('ok')"
```

You don't need to activate the venv to use histopipe. It runs the programs in the venv directly.

## Installation

Put the `histopipe` folder in `~/.emacs.d/lisp/` and add this to your init file. Change the paths to your own folders; forward slashes work on Windows.

```elisp
(use-package histopipe
  :load-path "~/.emacs.d/lisp/histopipe/"
  :commands (histopipe-run histopipe-status
             histopipe-download-slides histopipe-download-sample)
  :bind-keymap ("C-c h" . histopipe-command-map)
  :init
  ;; The manual on C-h R histopipe
  (with-eval-after-load 'info
    (add-to-list 'Info-additional-directory-list
                 (expand-file-name "~/.emacs.d/lisp/histopipe/")))
  :custom
  (histopipe-venv             "~/prostate/histo-env")
  (histopipe-slides-directory "~/prostate/slides")
  (histopipe-tiles-directory  "~/prostate/tiles")
  (histopipe-masks-directory  "~/prostate/masks")
  (histopipe-train-csv        "~/prostate/train.csv")
  (histopipe-use-cpu t))      ; leave out if you have an NVIDIA GPU
```

Without use-package:

```elisp
(add-to-list 'load-path "~/.emacs.d/lisp/")
(require 'histopipe)
(setq histopipe-venv "~/prostate/histo-env"
      histopipe-slides-directory "~/prostate/slides"
      histopipe-tiles-directory "~/prostate/tiles")
(global-set-key (kbd "C-c h") histopipe-command-map)
```

## Quick start

1. **`C-c h D`**, then 5: download five Radboud slides with their masks.
2. **`C-c h r`**: tile, extract and cluster them. Watch the `*histopipe*` buffer.
3. **`C-c h s`**: open the slide list. Move to a slide and press **`v`** to see its cluster views.
4. Press **`n`** on the same slide to name the clusters as you flip through them.

## Folders and files

histopipe works with these folders. The tiles folder fills up as the pipeline runs.

```
prostate/
├── histo-env/                       the Python venv
├── train.csv                        PANDA slide list (id, provider, ISUP grade, Gleason score)
├── slides/<id>.tiff                 whole-slide images
├── masks/<id>_mask.tiff             label masks
└── tiles/
    ├── cluster_names.csv            your names for the clusters
    ├── cluster_model.npz / .json    histopipe: the centres of the shared clusters
    └── <id>/                        one folder per slide
        ├── tiles/                   the tile images
        ├── metadata.parquet         HistoPrep: tile positions
        ├── thumbnail.jpeg           HistoPrep: small picture of the slide
        ├── thumbnail_tiles.jpeg     HistoPrep: the same with the tiles drawn on
        ├── features.parquet         HistoEncoder: one feature vector per tile
        ├── clusters.parquet         histopipe: the shared cluster of each tile
        ├── cluster_views/           histopipe: grids, overlay and summary
        ├── slide_clusters.parquet   histopipe: the slide's own clusters
        └── slide_cluster_views/     histopipe: their grids, overlay and summary
```

## Downloading slides from Kaggle

PANDA slides are large (often 100 MB or more each), so download a handful at a time.

**One-time setup:**

1. On Kaggle, open *Settings → API → Generate New Token*. Save the token, on its own, in `~/.config/kaggle/access_token` and make it private:

   ```sh
   mkdir -p ~/.config/kaggle
   printf '%s\n' '<token>' > ~/.config/kaggle/access_token
   chmod 600 ~/.config/kaggle/access_token
   ```

   histopipe passes the file's path to the kaggle CLI in `KAGGLE_API_TOKEN`, so Emacs never reads the token and no restart is needed. Use another file by setting `histopipe-kaggle-token-file`. A `KAGGLE_API_TOKEN` already in Emacs's environment takes precedence.
2. Accept the [competition rules](https://www.kaggle.com/c/prostate-cancer-grade-assessment/rules). Without this, Kaggle refuses every download.

**Commands:**

| Key | Command | What it does |
|-----|---------|--------------|
| `C-c h d` | `histopipe-download-slides` | Downloads the slides you name, with their masks. Paste ids or file names, such as `0005f7aaab2800f6170c399693a96917.tiff`, separated by spaces or commas. An id under the cursor is offered as the default. |
| `C-u C-c h d` | | The same without masks (or with them, if `histopipe-download-masks` is nil). |
| `C-c h D` | `histopipe-download-sample` | Downloads `train.csv` if needed, then picks N slides you don't have yet from one data provider, spread evenly over ISUP grades 0 to 5. |
| `C-c h u` | `histopipe-unpack-downloads` | Unpacks slides and masks that were downloaded but are still zipped, including any left in `train_images/` or `train_label_masks/` subfolders by older versions of histopipe. |

Choose **radboud** for Gleason work: its masks mark stroma, benign tissue and Gleason patterns 3, 4 and 5. **karolinska** masks only mark benign versus cancer.

Files you already have are skipped. A slide without a mask is noted in the log, and the other downloads go on. If Kaggle sends a file zipped, histopipe unpacks it.

## Running the pipeline

| Key | Command | What it runs |
|-----|---------|--------------|
| `C-c h r` | `histopipe-run` | Tile, extract and cluster, then cluster views. |
| `C-u C-c h r` | | Asks for the slides and tiles folders first. |
| `C-u C-u C-c h r` | | Also redoes slides that are already tiled or extracted. |
| `C-c h t` | `histopipe-tile` | Only tiling. |
| `C-c h e` | `histopipe-extract` | Only feature extraction. |
| `C-c h c` | `histopipe-cluster` | Fits the shared clusters again, to every slide. This renumbers them. With `C-u`, asks for the numbers of clusters. |
| `C-c h o` | `histopipe-slide-cluster` | Clusters one slide on its own and opens the views. With `C-u`, asks for the number of clusters. |
| `C-c h k` | `histopipe-stop` | Stops the running step and the rest of the queue. |

What each step skips:

- **Tile** skips slides whose folder already has `metadata.parquet`. A slide whose tiling was interrupted is tiled again.
- **Extract** skips slide folders that already have `features.parquet`.
- **Cluster** only gives clusters to slides that don't have them yet, and leaves the others as they are. See below.

Clustering is done for each number in `histopipe-clusters` (8, 16, 32 and 64 by default). Each becomes a column of `clusters.parquet`, named `n_clusters=8`, `n_clusters=16` and so on.

### Shared clusters

The clusters in `clusters.parquet` are shared by all slides: cluster 3 is the same kind of tissue on every slide. That is what lets cluster names apply everywhere and the shares in `summary.csv` be compared between slides.

- **The first time**, k-means is fitted to the tiles of every slide with features. The cluster centres are saved in `tiles/cluster_model.npz`, with a description in `cluster_model.json`.
- **After that**, a new slide's tiles each get the cluster of the nearest saved centre. The other slides keep their numbers, so names and views stay valid.
- **`C-c h c` fits again**, to every slide. Do this after adding many slides that look different from the ones the model was fitted to. It **renumbers the clusters**, so cluster names, views and anything else keyed by cluster number no longer match.
- The model is also fitted again when `histopipe-clusters` asks for a number of clusters it doesn't have.
- **Clusters made by older versions of histopipe**, with HistoEncoder, are kept: the first run saves the average features of each existing cluster as its centre, without rewriting any `clusters.parquet`. The nearest centre gives 96 to 98% of the old tiles the cluster they already had, so new slides are assigned the same way, apart from a few tiles near the boundaries.

### Each slide's own clusters

`o` in the slide list, or `C-c h o`, clusters one slide on its own features into `histopipe-slide-clusters` clusters (8 by default), in `slide_clusters.parquet`, and shows them in `slide_cluster_views`. These follow the slide's own tissue more finely, but their numbers mean nothing on another slide: own cluster 2 has nothing to do with shared cluster 2 or with own cluster 2 of another slide. They are not named. They never change the shared clusters, and `r` makes them too.

## The slide list

**`C-c h s`** lists every slide, downloaded or tiled, with how far the pipeline got:

```
Slide                                   Tiles  Features  Clusters  Own
000920ad0b612851f8e01bcc880d9b3d         2981  yes       yes       yes
0005f7aaab2800f6170c399693a96917            -  -         -         -
```

A `-` under Tiles means the slide is downloaded but not tiled yet. Own says whether the slide has its own clusters. PND is the ISUP grade predicted by the PANDA ensemble and True the grade in `train.csv`.

A summary of the keys is shown above the list, with the column names right below it; `?` lists every key. Set `histopipe-status-show-keys` to nil to hide the summary and keep the column names fixed in the header line instead.

Ordinary image viewers can struggle with whole-slide images, which are often tens of thousands of pixels across. For a viewer made for them, install [QuPath](https://qupath.github.io/) and set `histopipe-slide-viewer` to its program, for example `"QuPath"` (it must be on `exec-path`) or its full path.

| Key | What it does on the slide under the cursor |
|-----|--------------------------------------------|
| `RET` | Opens the slide in an external program: your system's default for `.tiff` files, or `histopipe-slide-viewer`. |
| `d` | Opens its folder in Dired. |
| `t` | Shows the thumbnail with its tiles drawn on. |
| `v` | Makes its cluster views and opens them. `C-u v` asks which clustering to show. |
| `o` | Clusters it on its own and opens those views (see [Each slide's own clusters](#each-slides-own-clusters)). `C-u o` asks for the number of clusters. |
| `n` | Names its clusters, one grid at a time. |
| `x` | Writes all its parquet files as CSV. |
| `p` | Grades it with the PANDA ensemble (see [PANDA 1st-place ensemble](#panda-1st-place-ensemble)). |
| `P` | Opens the ensemble's results, `pnd_slides.csv`. |
| `r` | Runs the pipeline on this slide alone: tiles it, extracts its features, gives it the nearest saved shared clusters, clusters it on its own, and makes the views of both. Other slides are not touched, unless there is no saved cluster model yet. `C-u r` redoes its tiles and features. |
| `R` | Runs the pipeline on every slide. |
| `k` | Stops the pipeline. |
| `l` | Shows the `*histopipe*` log. |
| `g` | Refreshes the list. |
| `S` | Sorts by the column under the cursor; again to reverse. |
| `?` | Lists every key. |

## Cluster views

After clustering, histopipe writes a `cluster_views` folder into the folder of each slide it clustered (turn this off with `histopipe-views-after-cluster`). Own clusters get the same files in `slide_cluster_views`, without names:

- **`cluster_0.jpg` … `cluster_7.jpg`**: a grid of 16 example tiles from each cluster, with the cluster's name and tile count on top. Flip through these to see what each cluster is.
- **`overlay.jpg`**: the slide thumbnail with every tile coloured by its cluster, and a legend, so you can see where each pattern sits on the tissue.
- **`summary.csv`**: one row per cluster with its name, number of tiles and percentage of the slide, largest first.

```csv
cluster,name,tiles,percent
0,stroma,1204,40.4
3,"tumour glands",611,20.5
5,,402,13.5
```

The views show `histopipe-view-column`, which is `n_clusters=8` by default. To look at a finer split, press `C-u v` and pick `n_clusters=16`. `C-c h V` remakes the views of every slide, for example after renaming clusters.

## Naming clusters

Press **`n`** on a slide in the slide list. histopipe shows each cluster's grid next to the minibuffer and asks for a name, such as "benign glands", "stroma", "tumour glands" or "edge/fold artifact".

- **RET** keeps the name the cluster already has.
- **`-`** removes the name.

The names are saved in `tiles/cluster_names.csv` and apply to **every** slide, since cluster numbers are shared. After naming, the slide's views are redone so the legend and summary show the names. Press `C-c h V` to update the other slides.

Names belong to one clustering: names for `n_clusters=8` don't carry over to `n_clusters=16`. New slides get the saved clusters, so names stay valid. **If you fit the clusters again with `C-c h c`, the numbers change**, so name the clusters again.

## Parquet to CSV

Parquet files can't be opened in a text editor or Excel. histopipe writes them as CSV next to the original: `features.parquet` becomes `features.csv`.

- **`C-c h x`** converts a file you choose. In Dired, it converts the marked parquet files.
- **`x`** in the slide list converts all parquet files of that slide.

To make the CSV easier to read, the full tile path becomes just the tile's file name, in the first column, and decimals are rounded to 4 places (`histopipe-csv-decimals`). A single converted file opens in Emacs when it's ready.

`features.csv` is large: one row per tile and 384 feature columns.

## Gleason classifier

`gleason/gleason.py` trains a small classifier on top of HistoEncoder features to predict a Gleason pattern for every tile, and a Gleason score and ISUP grade for every slide. It uses histopipe's output folders and the Radboud label masks, and runs on a CPU in minutes. It also needs `pip install openslide-python openslide-bin` in the venv, to read the masks.

From your working folder, with the venv active, after `C-c h D` (radboud slides with masks) and `C-c h r`:

```bat
python gleason\gleason.py label      & rem tile labels from the masks -> tiles\<id>\labels.csv
python gleason\gleason.py train      & rem logistic regression; tests on 20% held-out slides
python gleason\gleason.py predict    & rem gleason_tiles.csv + gleason_map.jpg per slide, tiles\gleason_slides.csv
python gleason\gleason.py evaluate   & rem predicted vs. true ISUP grade from train.csv
```

The slide score follows the biopsy rule: the most common cancer pattern plus the highest other pattern. The status list (`C-c h s`, refresh with `g`) shows each slide's score in its **Gleason** column. `python gleason\gleason.py <command> --help` lists the options. This is a research model, not a diagnostic tool.

## Key reference

Bind `histopipe-command-map` to a prefix, here `C-c h`:

| Key | Command |
|-----|---------|
| `C-c h r` | `histopipe-run`: the whole pipeline |
| `C-c h t` / `e` | tile / extract only |
| `C-c h c` | `histopipe-cluster`: fit the shared clusters again |
| `C-c h o` | `histopipe-slide-cluster`: a slide's own clusters |
| `C-c h k` | `histopipe-stop` |
| `C-c h s` | `histopipe-status`: the slide list |
| `C-c h v` | `histopipe-view-slide`: cluster views of a slide |
| `C-c h V` | `histopipe-view-all`: cluster views of every slide |
| `C-c h n` | `histopipe-name-clusters` |
| `C-c h d` | `histopipe-download-slides` |
| `C-c h D` | `histopipe-download-sample` |
| `C-c h u` | `histopipe-unpack-downloads` |
| `C-c h x` | `histopipe-parquet-to-csv` |
| `C-c h p` | `histopipe-pnd-predict-all`: grade every slide with the PANDA ensemble |
| `C-c h P` | `histopipe-pnd-results`: open `pnd_slides.csv` |

In the `*histopipe*` log, `k` stops the pipeline and `s` opens the slide list.

## Customization

`M-x customize-group RET histopipe` shows all options.

| Option | Default | Meaning |
|--------|---------|---------|
| **Folders** | | |
| `histopipe-venv` | `"~/histo/histo-env"` | Python venv with histoencoder |
| `histopipe-slides-directory` | `"~/histo/slides"` | Whole-slide images |
| `histopipe-slide-pattern` | `"*.tiff"` | Which files in it are slides |
| `histopipe-tiles-directory` | `"~/histo/tiles"` | Pipeline output, one folder per slide |
| `histopipe-masks-directory` | `"~/histo/masks"` | Downloaded label masks |
| `histopipe-train-csv` | `"~/histo/train.csv"` | PANDA slide list |
| **Tiling** | | |
| `histopipe-level` | `0` | Pyramid level to cut tiles from (0 = full resolution) |
| `histopipe-tile-width` | `512` | Tile size in pixels |
| `histopipe-tile-overlap` | `0.5` | Overlap between neighbouring tiles, 0 to 1 |
| `histopipe-max-background` | `0.5` | Largest share of background a kept tile may have |
| **Features** | | |
| `histopipe-model` | `"prostate_small"` | `prostate_small` or `prostate_medium` |
| `histopipe-num-blocks` | `1` | Attention blocks whose outputs make up the features |
| `histopipe-avg-pool` | `nil` | Also append average-pooled features |
| `histopipe-batch-size` | `16` | Tiles per batch |
| `histopipe-workers` | `4` | Data loading processes. All cores can hang on Windows. |
| `histopipe-use-cpu` | `nil` | `t` to skip the GPU check |
| **Clusters and views** | | |
| `histopipe-clusters` | `(8 16 32 64)` | Numbers of shared clusters |
| `histopipe-slide-clusters` | `8` | Number of each slide's own clusters |
| `histopipe-view-column` | `"n_clusters=8"` | Clustering shown in the views |
| `histopipe-view-tiles-per-cluster` | `16` | Example tiles per grid |
| `histopipe-view-tile-px` | `128` | Size of each example tile |
| `histopipe-views-after-cluster` | `t` | Make views automatically after clustering |
| `histopipe-slide-viewer` | `nil` | Program `RET` opens slides with; nil is the system default |
| `histopipe-status-show-keys` | `t` | Show a key summary above the slide list |
| `histopipe-view-script` | `nil` | Your own view script instead of the built-in views |
| **Downloads and CSV** | | |
| `histopipe-kaggle-competition` | `"prostate-cancer-grade-assessment"` | Kaggle competition |
| `histopipe-kaggle-token-file` | `"~/.config/kaggle/access_token"` | File with your Kaggle API token, used when `KAGGLE_API_TOKEN` is unset |
| `histopipe-download-masks` | `t` | Download masks with slides |
| `histopipe-csv-decimals` | `4` | Decimals kept in CSV files |

## Running without a GPU

Everything works on the CPU; feature extraction is the slow part. To keep it manageable:

- Set `histopipe-use-cpu` to `t`.
- Set `histopipe-tile-overlap` to `0.0`. That makes about 4 times fewer tiles than 0.5, and still covers all the tissue.
- Keep `prostate_small`. `prostate_medium` is bigger and slower.
- Time one slide first: the log shows "extract done in" for each run.

## Troubleshooting

**`pip install histoencoder` says "Cannot install … conflicting dependencies … torchvision".**
Your Python is 3.12 or newer. Make the venv with Python 3.11, as in [Requirements](#requirements).

**The cluster step says a slide "has 768 features but the cluster model 384".**
The features were extracted with other settings (`histopipe-num-blocks`, `histopipe-avg-pool` or the model) than the slides the clusters were fitted to. Fit them again with `C-c h c`, or extract with the old settings.

**Tiling fails with "Got unexpected extra arguments".**
You have an older histopipe.el that ran `HistoPrep.exe` directly. On Windows that program expands `*.tiff` into a list of file names before reading it. Update histopipe.el; it now starts HistoPrep through Python.

**A download fails with 401 or 403.**
There's no token in `~/.config/kaggle/access_token` (or `histopipe-kaggle-token-file`) or in `KAGGLE_API_TOKEN` (check with `M-x getenv`), the token is wrong or revoked, or you haven't accepted the competition rules. See [Downloading slides from Kaggle](#downloading-slides-from-kaggle).

**"… is not tiled yet" when pressing `x`, `v` or `RET` in the slide list.**
The slide is downloaded but hasn't been through the pipeline. Run `C-c h r`.

**Extraction seems stuck on Windows.**
Lower `histopipe-workers` to 2, or to 0 to load data in the main process.

**`overlay.jpg` looks shifted or the wrong size.**
histopipe reads the slide size through HistoPrep. If the slide file can't be found or opened, it estimates the size and says so in the log. Keep the slide in the slides folder under its original name.

## Running the tests

The tests live in `test/`, with stand-in versions of HistoPrep, HistoEncoder and kaggle in `test/w/venv/`, so they need no real slides, model or downloads. The stand-ins are shell scripts, so the tests run on Linux or macOS (or WSL), not in Windows Emacs. From the repository root:

```sh
emacs -Q --batch -L . -l test/histopipe-test.el -f ert-run-tests-batch-and-exit
```

Two tests use real polars and Pillow and are skipped unless you point them at a venv that has both, and at test data:

- `HISTOPIPE_POLARS_VENVS`: one or more venvs, separated by `:`
- `HISTOPIPE_TEST_PARQUET`: a folder with `features.parquet` and `clusters.parquet`
- `HISTOPIPE_TEST_VIEWS`: a slide folder with `tiles/`, `clusters.parquet` and `thumbnail.jpeg`

## PANDA 1st-place ensemble

`pnd/pnd_predict.py` runs the model ensemble that won the PANDA challenge (team PND) on your slides, on a CPU, as a benchmark for the Gleason classifier. It uses their published weights, which are licensed CC-BY-NC, for non-commercial use only. See [pnd/README.md](pnd/README.md) for setup and options.

From Emacs:

| Key | What it does |
| --- | --- |
| `C-c h p` | Grades every slide. Slides that are already graded are skipped, so a stopped run continues where it left off. |
| `C-u C-c h p` | Asks for the speed, whether to use only held-out models, and whether to regrade, then grades every slide. |
| `p` in the slide list | Grades the slide on that line (it is regraded if it was graded before). |
| `C-c h P` | Opens the results, `tiles/pnd_slides.csv`. |

The slide list gains a **PND** column with the predicted ISUP grade and a **True** column with the grade from train.csv. The first run clones their repository, which holds the weights (about 350 MB), into the folder above the tiles folder. It needs `git`; without git, download the repository's ZIP and unzip it there as `Kaggle-PANDA-1st-place-solution`. The venv needs the packages from [pnd/README.md](pnd/README.md#setup-windows-cpu).

| Option | Default | Meaning |
| --- | --- | --- |
| `histopipe-pnd-speed` | `full` | `full` (12-view TTA, minutes per slide), `no-tta` (under a minute) or `fast` (one model of each kind, seconds) |
| `histopipe-pnd-holdout` | `t` | use only the models that never trained on each slide; keep it on for PANDA train slides |
| `histopipe-pnd-directory` | `nil` | the repository with the weights; `nil` means `Kaggle-PANDA-1st-place-solution` next to the tiles folder |
| `histopipe-pnd-script` | `nil` | `pnd_predict.py`; `nil` finds `pnd/pnd_predict.py` next to histopipe.el, or `pnd_predict.py` next to the tiles folder |
| `histopipe-pnd-threads` | `nil` | CPU threads for torch |

From the command line:

```bat
python pnd\pnd_predict.py slides --pnd-dir Kaggle-PANDA-1st-place-solution --holdout
```

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
