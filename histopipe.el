;;; histopipe.el --- Run the HistoPrep/HistoEncoder slide-to-clusters pipeline -*- lexical-binding: t; -*-

;; Copyright (C) 2026 Hormoz Zamanpour Siahkal

;; Author: Hormoz Zamanpour Siahkal <n0w1ht@users.noreply.github.com>
;; Version: 0.1.0
;; Package-Requires: ((emacs "27.1"))
;; Keywords: tools, processes

;; This file is not part of GNU Emacs.

;; This program is free software; you can redistribute it and/or modify
;; it under the terms of the GNU General Public License as published by
;; the Free Software Foundation, either version 3 of the License, or
;; (at your option) any later version.

;; This program is distributed in the hope that it will be useful,
;; but WITHOUT ANY WARRANTY; without even the implied warranty of
;; MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
;; GNU General Public License for more details.

;; You should have received a copy of the GNU General Public License
;; along with this program.  If not, see <https://www.gnu.org/licenses/>.

;;; Commentary:

;; histopipe runs the three steps that take whole-slide images to
;; HistoEncoder tile clusters, asynchronously, with the output in the
;; *histopipe* buffer:
;;
;;   1. Tile     HistoPrep cuts slides into tiles
;;   2. Extract  HistoEncoder extracts a feature vector per tile
;;   3. Cluster  k-means groups the tiles of all slides into shared clusters
;;
;; The executables are taken from a Python virtual environment
;; (`histopipe-venv'), so it does not need to be activated.  Each step
;; only does what is missing: slides that are already tiled or already
;; have features are skipped, so the pipeline can be re-run after adding
;; slides or after an interruption.  The shared clusters are fitted
;; once and their centres saved in cluster_model.npz; new slides get the
;; nearest saved cluster, so a cluster id means the same tissue pattern
;; on every slide and adding a slide does not renumber the others.
;; `C-c h c' fits them again.  Each slide can also be clustered on its
;; own (`o' in the status buffer), kept apart in slide_clusters.parquet.
;;
;; Quick start:
;;
;;   (require 'histopipe)
;;   (setq histopipe-venv "C:/histo/histo-env"
;;         histopipe-slides-directory "C:/histo/slides"
;;         histopipe-tiles-directory "C:/histo/tiles")
;;   (global-set-key (kbd "C-c h") histopipe-command-map)
;;
;; Then `C-c h r' runs the whole pipeline (with a prefix argument it
;; asks for the folders first), `C-c h s' shows which slides are done,
;; and `C-c h k' stops a running step.  In the status buffer, `r' runs
;; the pipeline on the slide under the cursor, RET opens a slide's folder, `t' its tile thumbnail and `x' writes its parquet
;; files as CSV (`C-c h x' converts any parquet file, or the marked
;; ones in Dired).
;;
;; After clustering, each slide folder gets cluster_views/ with
;; cluster_<k>.jpg (a grid of example tiles per cluster), overlay.jpg
;; (the thumbnail coloured by cluster) and summary.csv (tiles and
;; share of the slide per cluster).  `v' on a slide remakes and opens
;; them, `C-c h V' remakes them for every slide, and `n' shows each
;; cluster's grid in turn and asks for a name such as "stroma" or
;; "tumour glands"; names go into the legend and summary.csv.
;;
;; Slides can be downloaded from the PANDA Kaggle competition with the
;; kaggle CLI (pip install kaggle in the same venv, your API token in
;; ~/.config/kaggle/access_token or KAGGLE_API_TOKEN, competition rules
;; accepted on the website):
;; `C-c h d' downloads slides by id, such as
;; 0005f7aaab2800f6170c399693a96917, with their label masks, and
;; `C-c h D' picks N slides of one data provider (radboud by default)
;; spread over ISUP grades, using train.csv.  `C-c h u' unpacks slides
;; and masks that were downloaded but left zipped.
;;
;; `C-c h p' grades every slide with the PANDA challenge's winning
;; ensemble (team PND, pnd/pnd_predict.py), cloning their weights
;; first if needed; `p' in the status list grades one slide, and the
;; PND and True columns show predicted and true ISUP grades.
;; `C-c h P' opens the results, tiles/pnd_slides.csv.

;;; Code:

(require 'ansi-color)
(require 'cl-lib)
(require 'subr-x)
(require 'tabulated-list)

(declare-function dired-get-marked-files "dired")

(defgroup histopipe nil
  "Run the HistoPrep/HistoEncoder slide-to-clusters pipeline."
  :group 'tools
  :prefix "histopipe-")

(defcustom histopipe-venv "~/histo/histo-env"
  "Python virtual environment where histoencoder is installed.
When nil, or when an executable is missing there, it is looked up
on `exec-path'."
  :type '(choice (const :tag "Use exec-path" nil) directory))

(defcustom histopipe-slides-directory "~/histo/slides"
  "Folder with the whole-slide images."
  :type 'directory)

(defcustom histopipe-slide-pattern "*.tiff"
  "Wildcard for slide files inside `histopipe-slides-directory'."
  :type 'string)

(defcustom histopipe-tiles-directory "~/histo/tiles"
  "Output folder: HistoPrep makes one subfolder per slide."
  :type 'directory)

(defcustom histopipe-level 0
  "Slide pyramid level to cut tiles from."
  :type 'integer)

(defcustom histopipe-tile-width 512
  "Tile width in pixels."
  :type 'integer)

(defcustom histopipe-tile-overlap 0.5
  "Overlap between neighbouring tiles, from 0 to 1."
  :type 'number)

(defcustom histopipe-max-background 0.5
  "Largest fraction of background a kept tile may have."
  :type 'number)

(defcustom histopipe-model "prostate_small"
  "HistoEncoder model."
  :type '(choice (const "prostate_small") (const "prostate_medium")))

(defcustom histopipe-num-blocks 1
  "Number of last attention blocks whose outputs make up the features."
  :type 'integer)

(defcustom histopipe-avg-pool nil
  "Non-nil appends the average-pooled patch tokens to the features."
  :type 'boolean)

(defcustom histopipe-batch-size 16
  "Batch size for feature extraction."
  :type 'integer)

(defcustom histopipe-workers 4
  "Data loading processes.  Using every core can hang on Windows."
  :type 'integer)

(defcustom histopipe-use-cpu nil
  "Non-nil extracts features on the CPU even when a GPU is found."
  :type 'boolean)

(defcustom histopipe-clusters '(8 16 32 64)
  "Numbers of shared clusters; each becomes a column of clusters.parquet."
  :type '(repeat integer))

(defcustom histopipe-slide-clusters 8
  "Number of clusters in each slide's own clustering, slide_clusters.parquet.
These split one slide by its own tissue, so cluster 2 of one slide
has nothing to do with cluster 2 of another.  Compare slides with
the shared clusters, `histopipe-clusters'."
  :type 'integer)

(defcustom histopipe-view-column "n_clusters=8"
  "Clustering shown in cluster_views, a column of clusters.parquet."
  :type 'string)

(defcustom histopipe-view-tiles-per-cluster 16
  "Example tiles in each cluster_<k>.jpg grid."
  :type 'integer)

(defcustom histopipe-view-tile-px 128
  "Size in pixels of each example tile in the grids."
  :type 'integer)

(defcustom histopipe-views-after-cluster t
  "Non-nil makes the views of each slide the cluster steps cluster."
  :type 'boolean)

(defcustom histopipe-view-script nil
  "Your own script to make cluster_views instead of the built-in one.
It is called as SCRIPT SLIDE-FOLDER --slide SLIDE-FILE --column
COLUMN.  Leave it nil to use the built-in views, which also show
cluster names."
  :type '(choice (const :tag "Built-in" nil) file))

(defcustom histopipe-kaggle-competition "prostate-cancer-grade-assessment"
  "Kaggle competition that slides are downloaded from (PANDA)."
  :type 'string)

(defcustom histopipe-kaggle-token-file "~/.config/kaggle/access_token"
  "File holding your Kaggle API token, used when KAGGLE_API_TOKEN is unset.
The kaggle CLI is given the file's path in KAGGLE_API_TOKEN and
reads the token itself.  nil means only the environment is used."
  :type '(choice (const :tag "Environment only" nil) file))

(defcustom histopipe-masks-directory "~/histo/masks"
  "Folder for downloaded label masks (<id>_mask.tiff)."
  :type 'directory)

(defcustom histopipe-train-csv "~/histo/train.csv"
  "Where the competition's train.csv is kept."
  :type 'file)

(defcustom histopipe-download-masks t
  "Non-nil downloads each slide's label mask along with it."
  :type 'boolean)

(defconst histopipe-steps '(tile extract cluster)
  "Pipeline steps, in order.")

(defvar histopipe--process nil
  "The running pipeline process, if any.")

(defvar histopipe--queue nil
  "Steps still to run after the current one.")

(defvar histopipe--overwrite nil
  "Non-nil while a run redoes slides that are already done.")

(defvar histopipe--finish #'ignore
  "Function called when the queue has run to the end.")

;;;; Paths

(defun histopipe--tiles () (file-name-as-directory (expand-file-name histopipe-tiles-directory)))
(defun histopipe--slides () (file-name-as-directory (expand-file-name histopipe-slides-directory)))

(defun histopipe--executable (name)
  "Return the full path of executable NAME, preferring `histopipe-venv'."
  (or (and histopipe-venv
           (cl-some (lambda (dir)
                      (cl-some (lambda (file)
                                 (let ((path (expand-file-name file (expand-file-name dir histopipe-venv))))
                                   (and (file-regular-p path) (file-executable-p path) path)))
                               (list (concat name ".exe") name)))
                    '("Scripts" "bin")))
      (executable-find name)
      (user-error "Cannot find %s in %s or on exec-path" name (or histopipe-venv "the venv"))))

(defun histopipe--slide-files ()
  "Slide files matching `histopipe-slide-pattern'."
  (cl-remove-if-not #'file-regular-p
                    (file-expand-wildcards (concat (histopipe--slides) histopipe-slide-pattern) t)))

(defun histopipe--slide-dir (slide)
  "Output folder of SLIDE, a slide file name."
  (expand-file-name (file-name-base slide) (histopipe--tiles)))

(defun histopipe--tiled-p (dir)
  "Non-nil when HistoPrep finished slide folder DIR."
  (or (file-exists-p (expand-file-name "metadata.parquet" dir))
      (file-exists-p (expand-file-name "metadata.csv" dir))))

(defun histopipe--slide-dirs ()
  "Slide folders under the tiles folder that contain tile images."
  (when (file-directory-p (histopipe--tiles))
    (cl-remove-if-not
     (lambda (dir) (file-directory-p (expand-file-name "tiles" dir)))
     (directory-files (histopipe--tiles) t "\\`[^.]"))))

(defun histopipe--has (dir file)
  (file-exists-p (expand-file-name file dir)))

(defun histopipe--number (n)
  "N as a string with a dot as decimal separator."
  (if (integerp n) (number-to-string n) (format "%s" n)))

;;;; Commands for each step

(defconst histopipe--histoprep-script
  "import sys; from histoprep._cli import cut_slides; cut_slides.main(args=sys.argv[1:], prog_name='HistoPrep')"
  "Runs HistoPrep with explicit arguments.
HistoPrep.exe would let click expand the *.tiff wildcard on
Windows, turning one --input pattern into many arguments.")

(defun histopipe--tile-command ()
  "Return (DESCRIPTION . ARGV) for the tile step, or a string why it is skipped."
  (let* ((slides (histopipe--slide-files))
         (pending (cl-remove-if (lambda (s) (and (not histopipe--overwrite)
                                                 (histopipe--tiled-p (histopipe--slide-dir s))))
                                slides)))
    (cond
     ((null slides)
      (user-error "No slides match %s in %s" histopipe-slide-pattern (histopipe--slides)))
     ((null pending) (format "all %d slides already tiled, skipping" (length slides)))
     (t (cons (format "Tiling %d of %d slides" (length pending) (length slides))
              (append
               (list (histopipe--executable "python") "-c" histopipe--histoprep-script
                     "--input" (concat (histopipe--slides) histopipe-slide-pattern)
                     "--output" (directory-file-name (histopipe--tiles))
                     "--level" (histopipe--number histopipe-level)
                     "--width" (histopipe--number histopipe-tile-width)
                     "--overlap" (histopipe--number histopipe-tile-overlap)
                     "--max-background" (histopipe--number histopipe-max-background)
                     "--num-workers" (histopipe--number histopipe-workers)
                     "--unfinished")
               (and histopipe--overwrite '("--overwrite"))))))))

(defun histopipe--extract-command ()
  "Return (DESCRIPTION . ARGV) for the extract step, or a string why it is skipped."
  (let* ((dirs (histopipe--slide-dirs))
         (pending (cl-remove-if (lambda (d) (and (not histopipe--overwrite)
                                                 (histopipe--has d "features.parquet")))
                                dirs)))
    (cond
     ((null dirs) (user-error "No tiled slides in %s; run the tile step first" (histopipe--tiles)))
     ((null pending) (format "features exist for all %d slides, skipping" (length dirs)))
     (t (cons (format "Extracting features for %d of %d slides" (length pending) (length dirs))
              (append
               (list (histopipe--executable "HistoEncoder") "extract"
                     "--input_dir" (directory-file-name (histopipe--tiles))
                     "--model-name" histopipe-model
                     "--num-blocks" (histopipe--number histopipe-num-blocks)
                     "--batch-size" (histopipe--number histopipe-batch-size)
                     "--num-workers" (histopipe--number histopipe-workers))
               (and histopipe-avg-pool '("--avg-pool"))
               (and histopipe-use-cpu '("--use-cpu"))
               (and histopipe--overwrite '("--overwrite"))))))))

(defconst histopipe--cluster-script
  "import json, os, sys
import numpy as np
import polars as pl

tiles, mode, ks = sys.argv[1:4]
targets = sys.argv[4:]
ks = [int(k) for k in ks.split(',')]
columns = [f'n_clusters={k}' for k in ks]
model_file = os.path.join(tiles, 'cluster_model.npz')
info_file = os.path.join(tiles, 'cluster_model.json')

def slide_dirs():
    return sorted(p for p in (os.path.join(tiles, d) for d in os.listdir(tiles) if not d.startswith('.'))
                  if os.path.isdir(os.path.join(p, 'tiles'))
                  and os.path.exists(os.path.join(p, 'features.parquet')))

def has_clusters(d):
    return os.path.exists(os.path.join(d, 'clusters.parquet'))

def read(d):
    df = pl.read_parquet(os.path.join(d, 'features.parquet'))
    feats = [c for c in df.columns if c.startswith('feat')]
    return df.select([c for c in df.columns if c not in feats]), df.select(feats).to_numpy().astype(np.float64)

def nearest(centres, X):
    # Clusters without tiles when adopted have no centre (NaN).
    ok = np.flatnonzero(np.isfinite(centres).all(axis=1))
    C = centres[ok]
    return ok[((C * C).sum(axis=1) - 2 * X @ C.T).argmin(axis=1)].astype(np.int32)

def save(centres, dirs, source):
    np.savez(model_file, **centres)
    with open(info_file, 'w', encoding='utf-8') as f:
        json.dump({'columns': list(centres), 'source': source,
                   'feature_dim': int(next(iter(centres.values())).shape[1]),
                   'slides': [os.path.basename(d) for d in dirs]}, f, indent=1)
    print(f'Saved the centres of {len(dirs)} slides in {model_file}', flush=True)

if targets == ['--all']:
    targets = slide_dirs()
elif targets == ['--missing']:
    targets = [d for d in slide_dirs() if not has_clusters(d)]
else:
    targets = [os.path.join(tiles, t) for t in targets]

if mode == 'fit':
    from sklearn.cluster import MiniBatchKMeans
    dirs = slide_dirs()
    X = np.concatenate([read(d)[1] for d in dirs])
    centres = {}
    for c, k in zip(columns, ks):
        if k > len(X):
            sys.exit(f'Cannot make {k} clusters of {len(X)} tiles')
        print(f'Fitting {k} clusters to {len(X)} tiles of {len(dirs)} slides', flush=True)
        centres[c] = MiniBatchKMeans(n_clusters=k, n_init='auto', random_state=0).fit(X).cluster_centers_
    save(centres, dirs, 'fit')
    targets = dirs
elif mode == 'adopt':
    # The centre of each existing cluster is the mean of its tiles' features.
    dirs = [d for d in slide_dirs() if has_clusters(d)]
    sums, counts = {}, {}
    for d in dirs:
        meta, X = read(d)
        clusters = pl.read_parquet(os.path.join(d, 'clusters.parquet'))
        missing = [c for c in columns if c not in clusters.columns]
        if missing:
            sys.exit(f'{d}/clusters.parquet has no {missing}; refit the clusters instead')
        row = {p: i for i, p in enumerate(meta['path'].to_list())}
        pairs = [(i, row[p]) for i, p in enumerate(clusters['path'].to_list()) if p in row]
        rows = np.array([r for _, r in pairs], dtype=int)
        for c, k in zip(columns, ks):
            labels = np.array(clusters[c].to_list())[[i for i, _ in pairs]]
            sums.setdefault(c, np.zeros((k, X.shape[1])))
            counts.setdefault(c, np.zeros(k))
            np.add.at(sums[c], labels, X[rows])
            np.add.at(counts[c], labels, 1)
    with np.errstate(invalid='ignore', divide='ignore'):
        save({c: sums[c] / counts[c][:, None] for c in columns}, dirs, 'adopted')
elif mode != 'assign':
    sys.exit(f'Unknown mode {mode}')

with np.load(model_file) as z:
    centres = {c: z[c] for c in columns}
for d in targets:
    meta, X = read(d)
    if X.shape[1] != centres[columns[0]].shape[1]:
        sys.exit(f'{d} has {X.shape[1]} features but the cluster model {centres[columns[0]].shape[1]}; '
                 'refit the clusters')
    meta.with_columns([pl.Series(c, nearest(centres[c], X)) for c in columns]).write_parquet(
        os.path.join(d, 'clusters.parquet'))
    print(f'{os.path.basename(d)}: {len(X)} tiles', flush=True)
"
  "Fits, adopts or assigns the shared clusters.
Arguments: TILES-FOLDER MODE NUMBERS TARGET..., NUMBERS separated by
commas.  MODE fit fits k-means to every slide with features and
saves the centres in cluster_model.npz; adopt saves the centres of
the clusters.parquet files already there.  Then, and in mode assign,
each TARGET slide gets the cluster of the nearest centre.  TARGET is
slide folder names, --missing (slides without clusters.parquet) or
--all.  Fit writes every slide.")

(defun histopipe--cluster-model-columns ()
  "Columns of the saved cluster model, or nil when there is none."
  (let ((info (expand-file-name "cluster_model.json" (histopipe--tiles))))
    (when (and (file-exists-p info)
               (file-exists-p (expand-file-name "cluster_model.npz" (histopipe--tiles))))
      (with-temp-buffer
        (insert-file-contents info)
        (append (gethash "columns" (json-parse-buffer)) nil)))))

(defun histopipe--cluster-command (&optional refit slides)
  "Return (DESCRIPTION . ARGV) for the shared clusters, or why they are skipped.
The first time, or with REFIT, k-means is fitted to every slide with
features and the centres are saved in cluster_model.npz in the tiles
folder.  This renumbers the clusters.  Later runs give the slides
without clusters, or SLIDES (names), the cluster of the nearest
centre, so the other slides keep their numbers.  Clusters made
before there was a saved model are kept: their centres become it."
  (let* ((done (cl-remove-if-not (lambda (d) (histopipe--has d "features.parquet"))
                                 (histopipe--slide-dirs)))
         (clustered (cl-remove-if-not (lambda (d) (histopipe--has d "clusters.parquet")) done))
         (model (histopipe--cluster-model-columns))
         (columns (mapcar (lambda (k) (format "n_clusters=%d" k)) histopipe-clusters))
         (mode (cond (refit "fit")
                     (model (if (cl-subsetp columns model :test #'equal) "assign" "fit"))
                     (clustered "adopt")
                     (t "fit")))
         (targets (cond ((equal mode "fit") done)
                        (slides (mapcar #'histopipe--slide-dir slides))
                        (histopipe--overwrite done)
                        (t (cl-remove-if (lambda (d) (member d clustered)) done)))))
    (unless done
      (user-error "No features.parquet in %s; run the extract step first" (histopipe--tiles)))
    (dolist (dir targets)
      (unless (histopipe--has dir "features.parquet")
        (user-error "%s has no features.parquet; run the extract step first"
                    (file-name-nondirectory dir))))
    (if (and (equal mode "assign") (null targets))
        (format "all %d slides have clusters, skipping" (length done))
      (when histopipe-views-after-cluster
        ;; Run after this step, before anything queued later.
        (setq histopipe--queue
              (append (mapcar (lambda (d) (histopipe--view-step d histopipe-view-column)) targets)
                      histopipe--queue)))
      (cons (pcase mode
              ("fit" (format "Fitting %s clusters to %d slides%s"
                             (mapconcat #'number-to-string histopipe-clusters ", ") (length done)
                             (if clustered "; this renumbers the clusters, so names and views made before no longer match" "")))
              ("adopt" (format "Keeping the clusters of %d slides as the cluster model, assigning %d more"
                               (length clustered) (length targets)))
              (_ (format "Assigning %d slides to the saved clusters" (length targets))))
            (append (list (histopipe--executable "python") "-c" histopipe--cluster-script
                          (directory-file-name (histopipe--tiles)) mode
                          (mapconcat #'number-to-string histopipe-clusters ","))
                    (cond ((equal mode "fit") nil)
                          (slides slides)
                          (histopipe--overwrite '("--all"))
                          (t '("--missing"))))))))

(defconst histopipe--slide-cluster-script
  "import os, sys
import numpy as np
import polars as pl
from sklearn.cluster import MiniBatchKMeans

slide_dir, k = sys.argv[1], int(sys.argv[2])
df = pl.read_parquet(os.path.join(slide_dir, 'features.parquet'))
feats = [c for c in df.columns if c.startswith('feat')]
X = df.select(feats).to_numpy()
if k > len(X):
    sys.exit(f'Cannot make {k} clusters of {len(X)} tiles')
labels = MiniBatchKMeans(n_clusters=k, n_init='auto', random_state=0).fit_predict(X).astype(np.int32)
df.select([c for c in df.columns if c not in feats]).with_columns(
    [pl.Series(f'n_clusters={k}', labels)]).write_parquet(os.path.join(slide_dir, 'slide_clusters.parquet'))
print(f'{os.path.basename(slide_dir)}: {len(X)} tiles in {k} clusters of its own')
"
  "Clusters one slide by its own features into slide_clusters.parquet.
Arguments: SLIDE-FOLDER NUMBER-OF-CLUSTERS.")

(defun histopipe--slide-cluster-command (slide)
  "Return (DESCRIPTION . ARGV) for SLIDE's own clusters, then queue their views."
  (let ((dir (histopipe--slide-dir slide)))
    (unless (histopipe--has dir "features.parquet")
      (user-error "%s has no features.parquet; run the extract step first" slide))
    (when histopipe-views-after-cluster
      (push (histopipe--view-step dir (format "n_clusters=%d" histopipe-slide-clusters) t)
            histopipe--queue))
    (cons (format "Clustering %s into %d clusters of its own" slide histopipe-slide-clusters)
          (list (histopipe--executable "python") "-c" histopipe--slide-cluster-script
                dir (number-to-string histopipe-slide-clusters)))))

;;;; Commands for one slide

(defconst histopipe--extract-script
  "import sys
from pathlib import Path
import histoencoder.functional as F
from histoencoder._cli._extract import DEFAULTS, prepare_encoder, prepare_loader
slide_dir, model, blocks, avg_pool, batch, workers, cpu = sys.argv[1:]
slide_dir, cpu = Path(slide_dir), cpu == '1'
encoder = prepare_encoder(model, use_cpu=cpu)
loader = prepare_loader(tile_paths=list((slide_dir / 'tiles').iterdir()),
                        input_size=DEFAULTS['input_size'], batch_size=int(batch),
                        num_samples=DEFAULTS['num_samples'], num_workers=int(workers),
                        use_cpu=cpu)
F.save_features(output_dir=slide_dir, loader=loader, encoder=encoder,
                num_blocks=int(blocks), avg_pool=avg_pool == '1', overwrite=True, verbose=True)
print(f'Wrote {slide_dir / \"features.parquet\"}')
"
  "Extracts the features of one slide folder.
HistoEncoder extract only takes the folder of all slides.
Arguments: SLIDE-FOLDER MODEL NUM-BLOCKS AVG-POOL BATCH-SIZE
NUM-WORKERS USE-CPU, the flags as 1 or 0.")

(defun histopipe--glob-quote (file)
  "FILE with glob wildcards escaped, for HistoPrep's --input pattern."
  (replace-regexp-in-string "[][*?]" "[\\&]" file))

(defun histopipe--slide-tile-command (slide)
  "Return (DESCRIPTION . ARGV) for tiling SLIDE alone, or why it is skipped."
  (let ((file (histopipe--slide-file slide)))
    (cond
     ((and (not histopipe--overwrite) (histopipe--tiled-p (histopipe--slide-dir slide)))
      (format "%s already tiled, skipping" slide))
     ((null file) (user-error "%s is not in %s" slide (histopipe--slides)))
     (t (cons (format "Tiling %s" slide)
              (append
               (list (histopipe--executable "python") "-c" histopipe--histoprep-script
                     "--input" (histopipe--glob-quote file)
                     "--output" (directory-file-name (histopipe--tiles))
                     "--level" (histopipe--number histopipe-level)
                     "--width" (histopipe--number histopipe-tile-width)
                     "--overlap" (histopipe--number histopipe-tile-overlap)
                     "--max-background" (histopipe--number histopipe-max-background)
                     "--num-workers" (histopipe--number histopipe-workers)
                     "--unfinished")
               (and histopipe--overwrite '("--overwrite"))))))))

(defun histopipe--slide-extract-command (slide)
  "Return (DESCRIPTION . ARGV) for the features of SLIDE alone.
Or a string saying why it is skipped."
  (let ((dir (histopipe--slide-dir slide)))
    (cond
     ((not (file-directory-p (expand-file-name "tiles" dir)))
      (user-error "%s has no tiles; the tile step found no tissue or failed" slide))
     ((and (not histopipe--overwrite) (histopipe--has dir "features.parquet"))
      (format "features exist for %s, skipping" slide))
     (t (cons (format "Extracting features for %s" slide)
              (list (histopipe--executable "python") "-c" histopipe--extract-script
                    dir histopipe-model
                    (histopipe--number histopipe-num-blocks)
                    (if histopipe-avg-pool "1" "0")
                    (histopipe--number histopipe-batch-size)
                    (histopipe--number histopipe-workers)
                    (if histopipe-use-cpu "1" "0")))))))

(defun histopipe--command (step)
  "Return (DESCRIPTION . ARGV) for queue item STEP, a skip message or :done."
  (pcase step
    (`(,_ ,function . ,_) (funcall function))
    ('tile (histopipe--tile-command))
    ('extract (histopipe--extract-command))
    ('cluster (histopipe--cluster-command))))

;;;; Log buffer

(defvar histopipe-log-mode-map
  (let ((map (make-sparse-keymap)))
    (define-key map (kbd "k") #'histopipe-stop)
    (define-key map (kbd "s") #'histopipe-status)
    map)
  "Keymap for `histopipe-log-mode'.")

(define-derived-mode histopipe-log-mode special-mode "Histopipe"
  "Output of the histopipe pipeline.")

(defun histopipe--log-buffer ()
  (let ((buffer (get-buffer-create "*histopipe*")))
    (with-current-buffer buffer
      (unless (derived-mode-p 'histopipe-log-mode) (histopipe-log-mode)))
    buffer))

(defun histopipe--log (format-string &rest args)
  "Append a line made from FORMAT-STRING and ARGS to the log buffer."
  (with-current-buffer (histopipe--log-buffer)
    (let ((inhibit-read-only t))
      (save-excursion
        (goto-char (point-max))
        (unless (bolp) (insert "\n"))
        (insert (propertize (apply #'format format-string args) 'face 'bold) "\n")))))

(defun histopipe--filter (process string)
  "Insert STRING from PROCESS, letting carriage returns redraw progress bars."
  (when (buffer-live-p (process-buffer process))
    (with-current-buffer (process-buffer process)
      (let ((inhibit-read-only t)
            (follow (= (point) (process-mark process))))
        (save-excursion
          (goto-char (process-mark process))
          (let ((start (line-beginning-position)))
            (insert (ansi-color-apply string))
            (set-marker (process-mark process) (point))
            (let ((end (point-marker)))
              (goto-char start)
              (while (search-forward "\r" end t)
                (if (eq (char-after) ?\n)
                    (delete-char -1)
                  (delete-region (line-beginning-position) (point))))
              (set-marker end nil))))
        (when follow (goto-char (process-mark process)))))))

;;;; Running

(defun histopipe--step-name (step)
  "Name of queue item STEP for the log."
  (if (consp step) (car step) (symbol-name step)))

(defun histopipe--pipeline-summary ()
  (histopipe--log "Finished: %d of %d slide folders have clusters.parquet."
                  (cl-count-if (lambda (d) (histopipe--has d "clusters.parquet"))
                               (histopipe--slide-dirs))
                  (length (histopipe--slide-dirs))))

(defun histopipe--next ()
  "Start the next queued step.
A queue item is a step symbol from `histopipe-steps', or a list
\(NAME FUNCTION OPTIONAL) whose FUNCTION returns what
`histopipe--command' returns.  A failed OPTIONAL item does not stop
the queue."
  (if (null histopipe--queue)
      (progn
        (funcall histopipe--finish)
        (message "histopipe: finished"))
    (let* ((step (pop histopipe--queue))
           (name (histopipe--step-name step))
           (command (condition-case err (histopipe--command step)
                      (user-error
                       (histopipe--log "==> %s: %s" name (error-message-string err))
                       (setq histopipe--queue nil)
                       (message "histopipe: %s" (error-message-string err))
                       nil))))
      (cond
       ((null command))
       ((eq command :done) (histopipe--next))
       ((stringp command)
        (histopipe--log "==> %s: %s" name command)
        (histopipe--next))
       (t
        (histopipe--log "==> %s: %s" name (car command))
        (histopipe--log "%s" (mapconcat #'shell-quote-argument (cdr command) " "))
        (let ((process-environment (append '("PYTHONUTF8=1" "PYTHONIOENCODING=utf-8"
                                             "PYTHONUNBUFFERED=1")
                                           (histopipe--kaggle-environment)
                                           process-environment))
              (buffer (histopipe--log-buffer)))
          (setq histopipe--process
                (make-process
                 :name (format "histopipe-%s" name)
                 :buffer buffer
                 :command (cdr command)
                 :coding 'utf-8
                 :connection-type 'pipe
                 :noquery t
                 :filter #'histopipe--filter
                 :sentinel (histopipe--sentinel
                            name (and (consp step) (nth 2 step))
                            (float-time) (with-current-buffer buffer (point-max)))))
          (with-current-buffer buffer
            (set-marker (process-mark histopipe--process) (point-max)))))))))

(defun histopipe--output-has (process start string)
  "Non-nil when PROCESS printed STRING after buffer position START."
  (with-current-buffer (process-buffer process)
    (save-excursion
      (goto-char start)
      (search-forward string nil t))))

(defun histopipe--sentinel (name optional started start)
  "Return a sentinel for step NAME, started at float time STARTED.
Its output begins at START in the log buffer.  When OPTIONAL is
non-nil a failure does not stop the queue."
  (lambda (process _event)
    (unless (process-live-p process)
      (setq histopipe--process nil)
      (let ((code (process-exit-status process))
            (elapsed (round (- (float-time) started))))
        (cond
         ((and (eq (process-status process) 'exit) (zerop code))
          (histopipe--log "    %s done in %d:%02d:%02d" name
                          (/ elapsed 3600) (% (/ elapsed 60) 60) (% elapsed 60))
          (histopipe--next))
         ((and optional (eq (process-status process) 'exit))
          (histopipe--log "    %s failed (exit %s), continuing." name code)
          (histopipe--next))
         (t
          (setq histopipe--queue nil)
          (histopipe--log "    %s failed (%s %s)." name (process-status process) code)
          (when (cl-some (lambda (s) (histopipe--output-has process start s))
                         '("401" "403" "Unauthorized" "Forbidden" "kaggle.json" "Authentication required"))
            (histopipe--log "    Kaggle refused the download.  Save your API token (Kaggle > Settings > API)
    in %s or set KAGGLE_API_TOKEN, and accept the rules at https://www.kaggle.com/c/%s/rules"
                            (or histopipe-kaggle-token-file "a token file")
                            histopipe-kaggle-competition))
          (message "histopipe: %s failed" name)))))))

(defun histopipe-run-steps (steps &optional overwrite finish)
  "Run pipeline STEPS in order, skipping work already done.
With OVERWRITE non-nil, redo tiling and extraction for every slide.
FINISH is called with no arguments when every step succeeded; it
defaults to logging how many slides have clusters."
  (when (process-live-p histopipe--process)
    (user-error "The pipeline is already running; stop it with `histopipe-stop'"))
  (setq histopipe--queue (copy-sequence steps)
        histopipe--overwrite overwrite
        histopipe--finish (or finish #'histopipe--pipeline-summary))
  (with-current-buffer (histopipe--log-buffer)
    (let ((inhibit-read-only t))
      (erase-buffer)))
  (display-buffer (histopipe--log-buffer))
  (histopipe--log "Slides: %s%s" (histopipe--slides) histopipe-slide-pattern)
  (histopipe--log "Tiles:  %s" (histopipe--tiles))
  (histopipe--next))

(defun histopipe--read-directories ()
  "Ask for the slides and tiles folders and remember them for this session."
  (setq histopipe-slides-directory
        (read-directory-name "Slides folder: " histopipe-slides-directory nil t)
        histopipe-tiles-directory
        (read-directory-name "Tiles folder: " histopipe-tiles-directory)))

;;;###autoload
(defun histopipe-run (&optional arg)
  "Run tile, extract and cluster.
With one prefix ARG, ask for the slides and tiles folders first.
With two, also redo slides that are already tiled or extracted."
  (interactive "p")
  (when (> arg 1) (histopipe--read-directories))
  (histopipe-run-steps histopipe-steps (> arg 4)))

;;;###autoload
(defun histopipe--refresh-status ()
  (when-let* ((buffer (get-buffer "*histopipe-status*")))
    (with-current-buffer buffer (revert-buffer))))

(defun histopipe--read-slide-file ()
  "The slide on the current status line, or a slide file read from the minibuffer."
  (or (and (derived-mode-p 'histopipe-status-mode) (tabulated-list-get-id))
      (completing-read "Slide: " (mapcar #'file-name-base (histopipe--slide-files)) nil t)))

;;;###autoload
(defun histopipe-run-slide (slide &optional overwrite)
  "Run the pipeline on SLIDE alone.
Tiles it, extracts its features, gives its tiles the nearest of the
saved shared clusters, clusters it on its own, and makes the views
of both.  Other slides are not touched, unless there is no saved
cluster model yet; see `histopipe--cluster-command'.  With prefix
arg OVERWRITE, redo its tiles and features."
  (interactive (list (histopipe--read-slide-file) current-prefix-arg))
  (histopipe-run-steps
   (histopipe--run-slide-steps slide)
   overwrite
   (lambda ()
     (histopipe--log "Finished %s." slide)
     (histopipe--refresh-status))))

(defun histopipe--run-slide-steps (slide)
  "Queue items that run the pipeline on SLIDE alone."
  (list (list "tile" (lambda () (histopipe--slide-tile-command slide)))
        (list "extract" (lambda () (histopipe--slide-extract-command slide)))
        (list "cluster" (lambda () (histopipe--cluster-command nil (list slide))))
        (list "own clusters" (lambda () (histopipe--slide-cluster-command slide)))))

;;;###autoload
(defun histopipe-run-slide-and-grade (slide &optional overwrite)
  "Run the pipeline on SLIDE alone, then grade it with the PANDA ensemble.
That is `histopipe-run-slide' followed by
`histopipe-pnd-predict-slide': the slide is regraded if it was graded
before, and the grades of other slides are kept.  With prefix arg
OVERWRITE, redo its tiles and features."
  (interactive (list (histopipe--read-slide-file) current-prefix-arg))
  (histopipe-run-steps
   (append (histopipe--run-slide-steps slide) (histopipe--pnd-slide-steps slide))
   overwrite
   (lambda ()
     (histopipe--pnd-summary)
     (histopipe--log "Finished %s." slide)
     (histopipe--refresh-status))))

;;;###autoload
(defun histopipe-slide-cluster (slide &optional clusters)
  "Cluster SLIDE on its own features and show the views of these clusters.
They are kept apart from the shared clusters, in slide_clusters.parquet
and slide_cluster_views.  With a prefix argument, ask for the number
of CLUSTERS instead of `histopipe-slide-clusters'."
  (interactive (list (histopipe--read-slide-file)
                     (and current-prefix-arg
                          (read-number "Clusters: " histopipe-slide-clusters))))
  (let ((histopipe-slide-clusters (or clusters histopipe-slide-clusters))
        (histopipe-views-after-cluster t)
        (views (expand-file-name "slide_cluster_views" (histopipe--slide-dir slide))))
    ;; The command list is built when the step starts, inside this let.
    (histopipe-run-steps
     (list (list "own clusters" (lambda () (histopipe--slide-cluster-command slide))))
     nil (lambda ()
           (histopipe--refresh-status)
           (when (file-directory-p views) (dired-other-window views))))))

;;;###autoload
(defun histopipe-tile (&optional overwrite)
  "Cut slides into tiles.  With prefix arg OVERWRITE, redo every slide."
  (interactive "P")
  (histopipe-run-steps '(tile) overwrite))

;;;###autoload
(defun histopipe-extract (&optional overwrite)
  "Extract features.  With prefix arg OVERWRITE, redo every slide."
  (interactive "P")
  (histopipe-run-steps '(extract) overwrite))

;;;###autoload
(defun histopipe-cluster (&optional clusters)
  "Fit the shared clusters to the features of all slides again.
This renumbers the clusters of every slide, so cluster names and the
views made before no longer match.  The pipeline only fits them the
first time; later it gives new slides the nearest saved cluster.
With a prefix argument, ask for the numbers of CLUSTERS."
  (interactive
   (list (and current-prefix-arg
              (mapcar #'string-to-number
                      (split-string (read-string "Numbers of clusters: "
                                                 (mapconcat #'number-to-string histopipe-clusters " "))
                                    "[ ,]+" t)))))
  (let ((histopipe-clusters (or clusters histopipe-clusters)))
    ;; The command list is built when the step starts, inside this let.
    (histopipe-run-steps (list (list "cluster" (lambda () (histopipe--cluster-command t)))))))

;;;###autoload
(defun histopipe-stop ()
  "Stop the running step and the rest of the pipeline."
  (interactive)
  (setq histopipe--queue nil)
  (if (process-live-p histopipe--process)
      (progn (interrupt-process histopipe--process)
             (run-at-time 3 nil (lambda (p) (when (process-live-p p) (kill-process p)))
                          histopipe--process)
             (histopipe--log "Stopping..."))
    (message "histopipe: nothing is running")))

;;;; Kaggle downloads

(defun histopipe--masks () (file-name-as-directory (expand-file-name histopipe-masks-directory)))

(defun histopipe--kaggle-token-file ()
  "`histopipe-kaggle-token-file' expanded, or nil when it is unset or missing."
  (and histopipe-kaggle-token-file
       (let ((file (expand-file-name histopipe-kaggle-token-file)))
         (and (file-readable-p file) file))))

(defun histopipe--kaggle-environment ()
  "KAGGLE_API_TOKEN=<token file> when the environment has no token yet."
  (let ((file (and (not (getenv "KAGGLE_API_TOKEN")) (histopipe--kaggle-token-file))))
    (and file (list (concat "KAGGLE_API_TOKEN=" file)))))

(defun histopipe--slide-id (string)
  "Slide id in STRING, such as a file name, path or mask name."
  (let ((name (file-name-nondirectory (string-trim string))))
    (replace-regexp-in-string "\\(_mask\\)?\\(\\.tiff\\)?\\(\\.zip\\)?\\'" "" name)))

(defun histopipe--kaggle-step (remote dir &optional optional)
  "Queue item that downloads competition file REMOTE into DIR.
If Kaggle serves the file zipped, it is unpacked and the zip
removed.  With OPTIONAL non-nil, a failure does not stop the queue."
  (let* ((file (file-name-nondirectory remote))
         (local (expand-file-name file dir)))
    (list (format "download %s" file)
          (lambda ()
            (cond
             ((and (file-exists-p local) (not histopipe--overwrite))
              (format "%s already in %s, skipping" file dir))
             ((and (histopipe--downloaded-p local remote) (not histopipe--overwrite))
              (push (histopipe--unzip-step local remote) histopipe--queue)
              (format "%s downloaded earlier, unpacking it" file))
             (t
              (make-directory dir t)
              ;; The unzip item runs right after this download.
              (push (histopipe--unzip-step local remote) histopipe--queue)
              (cons (format "%s from Kaggle" remote)
                    (append (list (histopipe--executable "kaggle")
                                  "competitions" "download"
                                  "-f" remote "-p" (directory-file-name dir))
                            (and histopipe--overwrite '("-o"))
                            (list histopipe-kaggle-competition))))))
          optional)))

(defun histopipe--unzip-step (local remote)
  "Queue item that unpacks the download of REMOTE into LOCAL."
  (list (format "unzip %s" (file-name-nondirectory local))
        (lambda () (histopipe--unzip-command local remote))))

(defun histopipe--nested (local remote)
  "Where recent kaggle CLIs save REMOTE when asked for LOCAL, or nil.
They keep REMOTE's folder, so train_images/x.tiff lands in
train_images/ under the download folder."
  (and remote (file-name-directory remote)
       (expand-file-name (file-name-nondirectory local)
                         (expand-file-name (file-name-directory remote)
                                           (file-name-directory local)))))

(defun histopipe--zip (local remote)
  "The zip Kaggle saved for LOCAL (see `histopipe--nested'), or nil."
  (cl-find-if #'file-exists-p
              (cl-loop for f in (delq nil (list local (histopipe--nested local remote)))
                       append (list (concat f ".zip")
                                    (concat (file-name-sans-extension f) ".zip")))))

(defun histopipe--downloaded-p (local remote)
  "Non-nil when REMOTE was downloaded for LOCAL but not unpacked yet."
  (let ((nested (histopipe--nested local remote)))
    (or (histopipe--zip local remote) (and nested (file-exists-p nested)))))

(defun histopipe--unzip-command (local &optional remote)
  "Command that unpacks LOCAL.zip (or its .zip twin) and deletes the zip, or :done.
A file saved under REMOTE's folder (see `histopipe--nested') is
unpacked or moved next to LOCAL, and the emptied folder removed."
  (let* ((dir (file-name-directory local))
         (nested (histopipe--nested local remote))
         (sub (and nested (file-name-directory nested)))
         (zip (histopipe--zip local remote)))
    (when (and nested (file-exists-p nested) (not (file-exists-p local)))
      (rename-file nested local))
    (when (and sub (file-directory-p sub) (not zip)
               (null (directory-files sub nil directory-files-no-dot-files-regexp)))
      (delete-directory sub))
    (if (null zip)
        :done
      (cons (format "unpacking %s" (file-name-nondirectory zip))
            (list (histopipe--executable "python") "-c"
                  "import os, sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2]); os.remove(sys.argv[1])
try: os.rmdir(os.path.dirname(sys.argv[1]))
except OSError: pass"
                  zip (directory-file-name dir))))))

(defun histopipe--slide-steps (ids masks)
  "Queue items that download slides IDS, and their label masks if MASKS."
  (cl-mapcan
   (lambda (id)
     (cons (histopipe--kaggle-step (format "train_images/%s.tiff" id) (histopipe--slides))
           (and masks
                ;; Some slides have no mask; carry on without it.
                (list (histopipe--kaggle-step (format "train_label_masks/%s_mask.tiff" id)
                                              (histopipe--masks) t)))))
   ids))

(defun histopipe--download-summary ()
  (histopipe--log "Finished: %d slides in %s, %d masks in %s."
                  (length (histopipe--slide-files)) (histopipe--slides)
                  (length (and (file-directory-p (histopipe--masks))
                               (directory-files (histopipe--masks) nil "_mask\\.tiff\\'")))
                  (histopipe--masks)))

(defun histopipe--id-at-point ()
  (let ((thing (thing-at-point 'symbol t)))
    (and thing (string-match "[0-9a-f]\\{32\\}" thing) (match-string 0 thing))))

;;;###autoload
(defun histopipe-download-slides (ids &optional masks)
  "Download slides IDS of `histopipe-kaggle-competition' into the slides folder.
IDS are slide ids or file names such as
0005f7aaab2800f6170c399693a96917.tiff, separated by spaces, commas
or newlines.  Label masks are downloaded too when MASKS is non-nil;
interactively that is `histopipe-download-masks', inverted by a
prefix argument."
  (interactive
   (list (split-string (read-string "Slide ids: " (histopipe--id-at-point)) "[ ,;\n\t]+" t)
         (if current-prefix-arg (not histopipe-download-masks) histopipe-download-masks)))
  (let ((ids (delete-dups (mapcar #'histopipe--slide-id ids))))
    (unless ids (user-error "No slide ids given"))
    (histopipe-run-steps (histopipe--slide-steps ids masks) nil #'histopipe--download-summary)))

;;;###autoload
(defun histopipe-download-train-csv ()
  "Download train.csv (slide id, data provider, ISUP grade, Gleason score)."
  (interactive)
  (histopipe-run-steps
   (list (histopipe--kaggle-step "train.csv" (file-name-directory (expand-file-name histopipe-train-csv))))
   nil (lambda () (histopipe--log "Finished: %s" (expand-file-name histopipe-train-csv)))))

;;;###autoload
(defun histopipe-unpack-downloads ()
  "Unpack slides and masks that were downloaded but are still zipped.
This covers zips left in the slides and masks folders and in their
train_images/ and train_label_masks/ subfolders."
  (interactive)
  (let (steps seen)
    (pcase-dolist (`(,dir ,sub ,suffix) `((,(histopipe--slides) "train_images/" ".tiff")
                                         (,(histopipe--masks) "train_label_masks/" "_mask.tiff")))
      (dolist (file (append (file-expand-wildcards (concat dir "*.zip"))
                            (file-expand-wildcards (concat dir sub "*.zip"))
                            (file-expand-wildcards (concat dir sub "*.tiff"))))
        (let ((name (concat (histopipe--slide-id file) suffix)))
          (unless (member name seen)
            (push name seen)
            (push (histopipe--unzip-step (expand-file-name name dir) (concat sub name)) steps)))))
    (unless steps (user-error "Nothing to unpack"))
    (histopipe-run-steps (nreverse steps) nil #'histopipe--download-summary)))

(defun histopipe--read-train-csv ()
  "Rows of `histopipe-train-csv' as alists keyed by column name."
  (with-temp-buffer
    (insert-file-contents (expand-file-name histopipe-train-csv))
    (let* ((lines (split-string (buffer-string) "\r?\n" t))
           (header (split-string (car lines) ",")))
      (mapcar (lambda (line) (cl-mapcar #'cons header (split-string line ",")))
              (cdr lines)))))

(defun histopipe--sample-ids (n provider)
  "Pick N not yet downloaded slide ids from PROVIDER, spread over ISUP grades."
  (let* ((have (mapcar #'file-name-base (histopipe--slide-files)))
         (rows (cl-remove-if-not
                (lambda (row) (and (equal (cdr (assoc "data_provider" row)) provider)
                                   (not (member (cdr (assoc "image_id" row)) have))))
                (histopipe--read-train-csv)))
         (by-grade (make-hash-table :test #'equal))
         picked)
    (dolist (row rows)
      (push (cdr (assoc "image_id" row))
            (gethash (cdr (assoc "isup_grade" row)) by-grade)))
    (let ((grades (sort (hash-table-keys by-grade) #'string<)))
      ;; Shuffle within each grade, then take one per grade in turn.
      (dolist (grade grades)
        (puthash grade (mapcar #'cdr (sort (mapcar (lambda (id) (cons (random) id))
                                                   (gethash grade by-grade))
                                           (lambda (a b) (< (car a) (car b)))))
                 by-grade))
      (while (and (< (length picked) n)
                  (cl-some (lambda (g) (gethash g by-grade)) grades))
        (dolist (grade grades)
          (when (and (< (length picked) n) (gethash grade by-grade))
            (push (pop (gethash grade by-grade)) picked)))))
    (nreverse picked)))

;;;###autoload
(defun histopipe-download-sample (n &optional provider masks)
  "Download N slides from PROVIDER not downloaded yet, spread over ISUP grades.
PROVIDER is \"radboud\" (masks with Gleason 3/4/5) or \"karolinska\"
\(masks with benign/cancer only).  train.csv is downloaded first if
missing.  MASKS is as in `histopipe-download-slides'."
  (interactive
   (list (read-number "Number of slides: " 20)
         (completing-read "Data provider: " '("radboud" "karolinska") nil t nil nil "radboud")
         (if current-prefix-arg (not histopipe-download-masks) histopipe-download-masks)))
  (let ((provider (or provider "radboud")))
    (histopipe-run-steps
     (list (histopipe--kaggle-step "train.csv" (file-name-directory (expand-file-name histopipe-train-csv)))
           (list (format "pick %d %s slides" n provider)
                 (lambda ()
                   (let ((ids (histopipe--sample-ids n provider)))
                     (setq histopipe--queue (append (histopipe--slide-steps ids masks)
                                                    histopipe--queue))
                     (format "%d slides: %s" (length ids) (string-join ids " "))))))
     nil #'histopipe--download-summary)))

;;;; Status

(defvar histopipe-status-mode-map
  (let ((map (make-sparse-keymap)))
    (define-key map (kbd "RET") #'histopipe-status-open-slide)
    (define-key map (kbd "d") #'histopipe-status-open)
    (define-key map (kbd "t") #'histopipe-status-thumbnail)
    (define-key map (kbd "v") #'histopipe-view-slide)
    (define-key map (kbd "o") #'histopipe-slide-cluster)
    (define-key map (kbd "x") #'histopipe-slide-to-csv)
    (define-key map (kbd "n") #'histopipe-name-clusters)
    (define-key map (kbd "p") #'histopipe-pnd-predict-slide)
    (define-key map (kbd "P") #'histopipe-pnd-results)
    (define-key map (kbd "r") #'histopipe-run-slide)
    (define-key map (kbd "R") #'histopipe-run-slide-and-grade)
    (define-key map (kbd "k") #'histopipe-stop)
    (define-key map (kbd "l") #'histopipe-show-log)
    map)
  "Keymap for `histopipe-status-mode'.")

(defcustom histopipe-slide-viewer nil
  "Program that RET in the slide list opens slides with.
nil means the system's default for the file: xdg-open on GNU/Linux,
open on macOS, the file association on Windows.  A string is a
program such as \"QuPath\", given the slide file as its argument."
  :type '(choice (const :tag "System default" nil) string))

(defcustom histopipe-status-show-keys t
  "Non-nil shows a summary of the keys above the slide list."
  :type 'boolean)

(defconst histopipe--status-keys
  '((("RET" . "open slide") ("d" . "folder") ("t" . "thumbnail") ("v" . "cluster views") ("o" . "own clusters") ("n" . "name clusters")
     ("x" . "CSV") ("p" . "PND grade") ("P" . "PND results"))
    (("r" . "run on slide") ("R" . "run and grade slide") ("k" . "stop") ("l" . "log") ("g" . "refresh")
     ("S" . "sort by column") ("?" . "all keys")))
  "Lines of keys shown above the slide list.")

(defun histopipe--status-keys-string ()
  "The key summary shown above the slide list."
  (concat
   (mapconcat (lambda (line)
                (mapconcat (lambda (key)
                             (concat (propertize (car key) 'face 'help-key-binding) " " (cdr key)))
                           line "  "))
              histopipe--status-keys "\n")
   "\n\n"))

(defun histopipe-show-log ()
  "Show the `*histopipe*' log."
  (interactive)
  (pop-to-buffer (histopipe--log-buffer)))

(define-derived-mode histopipe-status-mode tabulated-list-mode "Histopipe-Status"
  "Slides and how far the pipeline got with each.
Tiles is the number of tiles, or - when the slide is not tiled yet.
Features and Clusters say whether those steps are done, Own whether
the slide has its own clusters (`histopipe-slide-cluster').  PND is the
ISUP grade predicted by `histopipe-pnd-predict-slide' and True the
grade in train.csv.  Commands act on the slide under the cursor:

\\{histopipe-status-mode-map}"
  (setq tabulated-list-format [("Slide" 36 t) ("Tiles" 8 histopipe--sort-tiles :right-align t)
                               ("Features" 9 t) ("Clusters" 9 t) ("Own" 4 t) ("PND" 4 t) ("True" 4 t)])
  (setq tabulated-list-sort-key '("Slide"))
  (add-hook 'tabulated-list-revert-hook #'histopipe--status-entries nil t)
  ;; Under the key summary, print the column names in the buffer, right
  ;; above the rows, rather than in the header line above the summary.
  (setq tabulated-list-use-header-line (not histopipe-status-show-keys))
  (tabulated-list-init-header)
  (remove-overlays nil nil 'histopipe-keys t)
  (when histopipe-status-show-keys
    ;; An empty overlay at the start survives the erase in each reprint,
    ;; and stays in front of the column names inserted there.
    (let ((ov (make-overlay (point-min) (point-min))))
      (overlay-put ov 'histopipe-keys t)
      (overlay-put ov 'before-string (histopipe--status-keys-string)))))

(defun histopipe--sort-tiles (a b)
  (< (string-to-number (aref (cadr a) 1)) (string-to-number (aref (cadr b) 1))))

(defun histopipe--status-entries ()
  (let* ((dirs (histopipe--slide-dirs))
         (pnd (histopipe--pnd-results))
         (names (delete-dups
                 (append (mapcar #'file-name-base (histopipe--slide-files))
                         (mapcar #'file-name-nondirectory dirs)))))
    (setq tabulated-list-entries
          (mapcar
           (lambda (name)
             (let* ((dir (expand-file-name name (histopipe--tiles)))
                    (tile-dir (expand-file-name "tiles" dir))
                    (tiles (if (file-directory-p tile-dir)
                               (length (directory-files tile-dir nil "\\`[^.]" t))
                             0)))
               (list name
                     (vector name
                             (if (histopipe--tiled-p dir) (number-to-string tiles) "-")
                             (if (histopipe--has dir "features.parquet") "yes" "-")
                             (if (histopipe--has dir "clusters.parquet") "yes" "-")
                             (if (histopipe--has dir "slide_clusters.parquet") "yes" "-")
                             (or (cdr (assoc "pnd_isup" (gethash name pnd))) "-")
                             (let ((true (cdr (assoc "isup_grade" (gethash name pnd)))))
                               (if (member true '(nil "")) "-" true))))))
           names))))

;;;###autoload
(defun histopipe-status ()
  "List slides with the pipeline steps done for each."
  (interactive)
  (with-current-buffer (get-buffer-create "*histopipe-status*")
    (histopipe-status-mode)
    (histopipe--status-entries)
    (tabulated-list-print t)
    (pop-to-buffer (current-buffer))))

(defun histopipe--read-slide ()
  "The slide on the current status line, or one read from the minibuffer."
  (or (and (derived-mode-p 'histopipe-status-mode) (tabulated-list-get-id))
      (completing-read "Slide: " (mapcar #'file-name-nondirectory (histopipe--slide-dirs)) nil t)))

(defun histopipe--output-dir (slide &optional needed)
  "Output folder of SLIDE.
Signal a clear error if it, or file NEEDED in it, is missing."
  (let ((dir (expand-file-name slide (histopipe--tiles))))
    (cond
     ((not (file-directory-p dir))
      (user-error "%s is not tiled yet; run the pipeline with `C-c h r' first" slide))
     ((and needed (not (file-exists-p (expand-file-name needed dir))))
      (user-error "%s has no %s yet; run the pipeline with `C-c h r' first" slide needed))
     (t dir))))

(defun histopipe-status-open (slide)
  "Open the output folder of SLIDE in Dired."
  (interactive (list (histopipe--read-slide)))
  (dired (histopipe--output-dir slide)))

(declare-function w32-shell-execute "w32fns.c")

(defun histopipe-status-open-slide (slide)
  "Open the file of SLIDE in `histopipe-slide-viewer'."
  (interactive (list (histopipe--read-slide)))
  (let ((file (or (histopipe--slide-file slide)
                  (user-error "%s is not in %s" slide (histopipe--slides)))))
    (cond
     (histopipe-slide-viewer
      (call-process (or (executable-find histopipe-slide-viewer)
                        (user-error "Cannot find %s; check `histopipe-slide-viewer'"
                                    histopipe-slide-viewer))
                    nil 0 nil file))
     ((eq system-type 'windows-nt) (w32-shell-execute "open" file))
     ((eq system-type 'darwin) (call-process "open" nil 0 nil file))
     (t (call-process (or (executable-find "xdg-open")
                          (user-error "No xdg-open; set `histopipe-slide-viewer'"))
                      nil 0 nil file)))
    (message "Opening %s" (file-name-nondirectory file))))

(defun histopipe-status-thumbnail (slide)
  "Show the thumbnail of SLIDE with its tiles drawn on it."
  (interactive (list (histopipe--read-slide)))
  (let ((dir (histopipe--output-dir slide)))
    (find-file-other-window
     (cl-find-if #'file-exists-p
                 (mapcar (lambda (f) (expand-file-name f dir))
                         '("thumbnail_tiles.jpeg" "thumbnail.jpeg"))))))

;;;; Cluster views

(defconst histopipe--views-script "import csv, math, os, random, sys
import polars as pl
from PIL import Image, ImageDraw

slide_dir, slide_file, column, per_cluster, tile_px, names_file = sys.argv[1:7]
per_cluster, tile_px = int(per_cluster), int(tile_px)
own = sys.argv[7:] == ['own']
COLORS = ['#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231', '#911eb4', '#46f0f0',
          '#f032e6', '#bcf60c', '#fabebe', '#008080', '#e6beff', '#9a6324', '#fffac8',
          '#800000', '#aaffc3', '#808000', '#ffd8b1', '#000075', '#808080']

clusters_file = 'slide_clusters.parquet' if own else 'clusters.parquet'
df = pl.read_parquet(os.path.join(slide_dir, clusters_file))
columns = [c for c in df.columns if c.startswith('n_clusters')]
if column not in columns:
    sys.exit(f'No column {column} in {clusters_file}; choose from {columns}')
ids = df[column].to_list()
paths = df['path'].to_list()
boxes = list(zip(*(df[c].to_list() for c in 'xywh')))
clusters = sorted(set(ids))

names = {}
if os.path.exists(names_file):
    with open(names_file, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['column'] == column and row['name'].strip():
                names[int(row['cluster'])] = row['name'].strip()
def label(k):
    if own:
        return f'own cluster {k}'
    return f'{k} {names[k]}' if k in names else f'cluster {k}'

out_dir = os.path.join(slide_dir, 'slide_cluster_views' if own else 'cluster_views')
os.makedirs(out_dir, exist_ok=True)
for f in os.listdir(out_dir):
    if f.startswith('cluster_') and f.endswith('.jpg'):
        os.remove(os.path.join(out_dir, f))

counts = {k: ids.count(k) for k in clusters}
with open(os.path.join(out_dir, 'summary.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['cluster', 'name', 'tiles', 'percent'])
    for k in sorted(clusters, key=lambda k: -counts[k]):
        w.writerow([k, names.get(k, ''), counts[k], round(100 * counts[k] / len(ids), 1)])
        print(f'cluster {k:>3}  {counts[k]:>7} tiles  {100 * counts[k] / len(ids):5.1f}%  {names.get(k, \"\")}')

def tile_file(p):
    if os.path.exists(p):
        return p
    alt = os.path.join(slide_dir, 'tiles', os.path.basename(p.replace('\\\\', '/')))
    return alt if os.path.exists(alt) else None

random.seed(0)
for k in clusters:
    files = [f for f in (tile_file(p) for p, c in zip(paths, ids) if c == k) if f]
    if not files:
        print(f'cluster {k}: tile images not found, skipped')
        continue
    files = random.sample(files, min(per_cluster, len(files)))
    cols = max(1, math.ceil(math.sqrt(len(files))))
    rows = math.ceil(len(files) / cols)
    grid = Image.new('RGB', (cols * tile_px, rows * tile_px + 24), 'white')
    for i, f in enumerate(files):
        with Image.open(f) as im:
            grid.paste(im.convert('RGB').resize((tile_px, tile_px)),
                       ((i % cols) * tile_px, 24 + (i // cols) * tile_px))
    ImageDraw.Draw(grid).text((6, 6), f'{label(k)}: {counts[k]} tiles', fill='black')
    grid.save(os.path.join(out_dir, f'cluster_{k}.jpg'), quality=90)

thumb_file = os.path.join(slide_dir, 'thumbnail.jpeg')
if not os.path.exists(thumb_file):
    print('No thumbnail.jpeg, skipping overlay')
    sys.exit(0)
thumb = Image.open(thumb_file).convert('RGBA')
width = None
if slide_file:
    try:
        from histoprep import SlideReader
        width = SlideReader(slide_file).dimensions[1]
    except Exception as e:
        print(f'Could not read slide size ({e}); estimating it')
if not width:
    # The thumbnail is a pyramid level: assume the next power of two.
    ratio = max(x + w for x, y, w, h in boxes) / thumb.width
    width = thumb.width * 2 ** math.ceil(math.log2(max(ratio, 1)))
scale = thumb.width / width
layer = Image.new('RGBA', thumb.size, (0, 0, 0, 0))
draw = ImageDraw.Draw(layer)
color = {k: COLORS[i % len(COLORS)] for i, k in enumerate(clusters)}
def rgba(h, a):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) + (a,)
for (x, y, w, h), k in zip(boxes, ids):
    draw.rectangle([x * scale, y * scale, (x + w) * scale, (y + h) * scale], fill=rgba(color[k], 90))
overlay = Image.alpha_composite(thumb, layer)
legend = 30 + 7 * max(len(label(k)) for k in clusters)
canvas = Image.new('RGB', (overlay.width + legend, max(overlay.height, 20 * len(clusters) + 10)), 'white')
canvas.paste(overlay.convert('RGB'), (0, 0))
d = ImageDraw.Draw(canvas)
for i, k in enumerate(clusters):
    y0 = 10 + i * 20
    d.rectangle([overlay.width + 10, y0, overlay.width + 24, y0 + 14], fill=color[k])
    d.text((overlay.width + 30, y0), label(k), fill='black')
canvas.save(os.path.join(out_dir, 'overlay.jpg'), quality=90)
print(f'Wrote {out_dir}')
"
  "Python that writes cluster_views for one slide.
Arguments: SLIDE-FOLDER SLIDE-FILE COLUMN TILES-PER-CLUSTER TILE-PX
NAMES-CSV [own].  With own it shows slide_clusters.parquet in
slide_cluster_views instead.  Only uses polars calls that exist in
old and new versions.")

(defun histopipe--names-file ()
  "CSV with the names given to clusters: column, cluster, name."
  (expand-file-name "cluster_names.csv" (histopipe--tiles)))

(defun histopipe--slide-file (slide)
  "The slide image of SLIDE, or nil."
  (cl-find-if (lambda (f) (string= (file-name-base f) slide)) (histopipe--slide-files)))

(defun histopipe--view-command (dir column &optional own)
  "Command that writes DIR/cluster_views for clustering COLUMN.
With OWN, DIR/slide_cluster_views for the slide's own clusters."
  (let* ((slide (file-name-nondirectory (directory-file-name dir)))
         (file (histopipe--slide-file slide))
         (clusters (if own "slide_clusters.parquet" "clusters.parquet")))
    (unless (file-exists-p (expand-file-name clusters dir))
      (user-error "%s has no %s yet; run the pipeline with `C-c h r' first" slide clusters))
    (cons (format "%s for %s (%s)" (if own "slide_cluster_views" "cluster_views") slide column)
          (if (and histopipe-view-script (not own))
              (append (list (histopipe--executable "python")
                            (expand-file-name histopipe-view-script) dir)
                      (and file (list "--slide" file))
                      (list "--column" column))
            (append (list (histopipe--executable "python") "-c" histopipe--views-script
                          dir (or file "") column
                          (number-to-string histopipe-view-tiles-per-cluster)
                          (number-to-string histopipe-view-tile-px)
                          (if own "" (histopipe--names-file)))
                    (and own '("own")))))))

(defun histopipe--view-step (dir column &optional own)
  "Queue item that makes the cluster views of slide folder DIR.
With OWN, the views of its own clusters.  A failure does not stop the queue."
  (list (format "%s %s" (if own "own views" "views") (file-name-nondirectory (directory-file-name dir)))
        (lambda () (histopipe--view-command dir column own))
        t))

(defun histopipe--read-column ()
  (completing-read "Clustering: "
                   (mapcar (lambda (n) (format "n_clusters=%d" n)) histopipe-clusters)
                   nil nil nil nil histopipe-view-column))

;;;###autoload
(defun histopipe-view-slide (slide &optional column)
  "Write SLIDE's cluster_views folder and open it.
It holds cluster_<k>.jpg (example tiles of each cluster),
overlay.jpg (the thumbnail coloured by cluster) and summary.csv
\(tiles and share of the slide per cluster, with your names).
COLUMN is the clustering, `histopipe-view-column' unless a prefix
argument asks for it."
  (interactive (list (histopipe--read-slide)
                     (and current-prefix-arg (histopipe--read-column))))
  (let* ((dir (histopipe--output-dir slide "clusters.parquet"))
         (views (expand-file-name "cluster_views" dir)))
    (histopipe-run-steps
     (list (histopipe--view-step dir (or column histopipe-view-column)))
     nil (lambda ()
           (when (file-directory-p views) (dired-other-window views))))))

;;;###autoload
(defun histopipe-view-all (&optional column)
  "Write cluster_views for every clustered slide.
With a prefix argument, ask for the clustering COLUMN."
  (interactive (list (and current-prefix-arg (histopipe--read-column))))
  (let ((dirs (cl-remove-if-not (lambda (d) (histopipe--has d "clusters.parquet"))
                                (histopipe--slide-dirs))))
    (unless dirs (user-error "No clustered slides yet; run the pipeline with `C-c h r' first"))
    (histopipe-run-steps
     (mapcar (lambda (d) (histopipe--view-step d (or column histopipe-view-column))) dirs)
     nil (lambda () (histopipe--log "Finished: cluster_views for %d slides." (length dirs))))))

;;;; Cluster names

(defun histopipe--csv-fields (line)
  "Split CSV LINE into fields, honouring double quotes."
  (let ((fields nil) (field "") (i 0) (quoted nil) (n (length line)))
    (while (< i n)
      (let ((c (aref line i)))
        (cond
         ((and quoted (eq c ?\") (< (1+ i) n) (eq (aref line (1+ i)) ?\"))
          (setq field (concat field "\"") i (1+ i)))
         ((eq c ?\") (setq quoted (not quoted)))
         ((and (eq c ?,) (not quoted)) (push field fields) (setq field ""))
         (t (setq field (concat field (string c))))))
      (setq i (1+ i)))
    (nreverse (cons field fields))))

(defun histopipe--csv-field (string)
  (if (string-match-p "[\",\n]" string)
      (concat "\"" (replace-regexp-in-string "\"" "\"\"" string) "\"")
    string))

(defun histopipe--read-names ()
  "Cluster names as a list of (COLUMN CLUSTER NAME)."
  (let ((file (histopipe--names-file)))
    (when (file-exists-p file)
      (with-temp-buffer
        (insert-file-contents file)
        (cl-loop for line in (cdr (split-string (buffer-string) "\r?\n" t))
                 for (column cluster name) = (histopipe--csv-fields line)
                 when (and cluster name)
                 collect (list column (string-to-number cluster) name))))))

(defun histopipe--write-names (names)
  "Save NAMES, a list of (COLUMN CLUSTER NAME), to the names file."
  (with-temp-file (histopipe--names-file)
    (insert "column,cluster,name\n")
    (dolist (entry (sort (copy-sequence names)
                         (lambda (a b) (if (equal (car a) (car b))
                                           (< (cadr a) (cadr b))
                                         (string< (car a) (car b))))))
      (insert (mapconcat #'histopipe--csv-field
                         (list (nth 0 entry) (number-to-string (nth 1 entry)) (nth 2 entry))
                         ",")
              "\n"))))

;;;###autoload
(defun histopipe-name-clusters (slide &optional column)
  "Show SLIDE's example grid of each cluster and ask for a name.
Names such as \"benign glands\", \"stroma\", \"tumour glands\" or
\"edge/fold artifact\" are kept in cluster_names.csv in the tiles
folder and apply to every slide, since clusters are shared.  RET
keeps a name, \"-\" removes it.  The slide's views are then redone.
Re-clustering after adding slides renumbers the clusters, so name
them again then."
  (interactive (list (histopipe--read-slide)
                     (and current-prefix-arg (histopipe--read-column))))
  (let* ((column (or column histopipe-view-column))
         (views (expand-file-name "cluster_views" (histopipe--output-dir slide "clusters.parquet")))
         (grids (and (file-directory-p views)
                     (sort (directory-files views t "\\`cluster_[0-9]+\\.jpg\\'")
                           (lambda (a b) (< (histopipe--grid-number a) (histopipe--grid-number b))))))
         (names (histopipe--read-names))
         (window (selected-window)))
    (unless grids
      (user-error "No cluster grids for %s yet; make them with `v' first" slide))
    (unwind-protect
        (dolist (grid grids)
          (let* ((k (histopipe--grid-number grid))
                 (old (nth 2 (cl-find-if (lambda (e) (and (equal (car e) column) (= (cadr e) k)))
                                         names)))
                 ;; Without image support (a terminal) the prompt names the file instead.
                 (buffer (and (display-images-p) (find-file-noselect grid))))
            (when buffer
              (display-buffer buffer '(display-buffer-use-some-window (inhibit-same-window . t))))
            (let ((name (string-trim (read-string (format "Cluster %d of %s%s (RET keeps%s): "
                                                          k column
                                                          (if buffer "" (format " [%s]" grid))
                                                          (if old (format " \"%s\"" old) ""))
                                                  nil nil old))))
              (setq names (cl-remove-if (lambda (e) (and (equal (car e) column) (= (cadr e) k)))
                                        names))
              (unless (member name '("" "-"))
                (push (list column k name) names)))
            (when buffer (kill-buffer buffer))))
      (histopipe--write-names names)
      (select-window window))
    (message "histopipe: saved names in %s" (histopipe--names-file))
    (histopipe-view-slide slide column)))

(defun histopipe--grid-number (file)
  (string-to-number (replace-regexp-in-string "\\`cluster_\\|\\.jpg\\'" "" (file-name-nondirectory file))))

;;;; Parquet to CSV

(defconst histopipe--csv-script
  "import os, sys, polars as pl
digits = int(sys.argv[1])
for src, dst in zip(sys.argv[2::2], sys.argv[3::2]):
    df = pl.read_parquet(src)
    if 'path' in df.columns:
        df = df.with_columns(pl.Series('tile', [os.path.basename(str(p)) for p in df['path']]))
        df = df.select(['tile'] + [c for c in df.columns if c not in ('tile', 'path')])
    df = df.with_columns([pl.col(c).round(digits) for c, t in zip(df.columns, df.dtypes)
                          if t in (pl.Float32, pl.Float64)])
    df.write_csv(dst)
    print(f'{dst}: {df.height} rows, {df.width} columns')
"
  "Python that writes each parquet file as CSV.
Uses only polars calls that exist in old and new versions.")

(defcustom histopipe-csv-decimals 4
  "Decimals kept for numbers with a fraction, such as features."
  :type 'integer)

(defun histopipe--csv-name (parquet)
  (concat (file-name-sans-extension parquet) ".csv"))

;;;###autoload
(defun histopipe-parquet-to-csv (files)
  "Write each parquet file in FILES as a CSV file next to it.
The tile path column becomes the tile file name, first, and
fractions are rounded to `histopipe-csv-decimals'.  In Dired the
marked files are used, otherwise a file is read from the
minibuffer.  A single result is opened when done."
  (interactive
   (list (or (and (derived-mode-p 'dired-mode)
                  (cl-remove-if-not (lambda (f) (string-suffix-p ".parquet" f))
                                    (dired-get-marked-files)))
             (list (read-file-name "Parquet file: " nil nil t nil
                                   (lambda (f) (or (file-directory-p f)
                                                   (string-suffix-p ".parquet" f))))))))
  (let ((files (mapcar #'expand-file-name files))
        (buffer (get-buffer-create "*histopipe-csv*"))
        (process-environment (cons "PYTHONUTF8=1" process-environment)))
    (unless files (user-error "No parquet files"))
    (with-current-buffer buffer (let ((inhibit-read-only t)) (erase-buffer)))
    (make-process
     :name "histopipe-csv"
     :buffer buffer
     :command (append (list (histopipe--executable "python") "-c" histopipe--csv-script
                            (number-to-string histopipe-csv-decimals))
                      (cl-mapcan (lambda (f) (list f (histopipe--csv-name f))) files))
     :sentinel (lambda (process _event)
                 (unless (process-live-p process)
                   (cond
                    ((not (zerop (process-exit-status process)))
                     (pop-to-buffer (process-buffer process))
                     (message "histopipe: CSV conversion failed"))
                    ((= (length files) 1)
                     (find-file-other-window (histopipe--csv-name (car files))))
                    (t (message "histopipe: wrote %d CSV files" (length files)))))))
    (message "histopipe: converting %d parquet file%s"
             (length files) (if (cdr files) "s" ""))))

;;;###autoload
(defun histopipe-slide-to-csv (slide)
  "Write every parquet file of SLIDE's output folder as CSV."
  (interactive (list (histopipe--read-slide)))
  (let ((files (directory-files (histopipe--output-dir slide) t "\\.parquet\\'")))
    (unless files (user-error "No parquet files for %s" slide))
    (histopipe-parquet-to-csv files)))

;;;; PANDA 1st-place ensemble

(defconst histopipe--directory
  (file-name-directory (or load-file-name buffer-file-name default-directory))
  "Folder histopipe.el was loaded from.")

(defcustom histopipe-pnd-script nil
  "pnd_predict.py, which runs the PANDA 1st-place ensemble.
nil looks for pnd/pnd_predict.py next to histopipe.el, then for
pnd_predict.py in the folder above the tiles folder."
  :type '(choice (const :tag "Find it" nil) file))

(defcustom histopipe-pnd-directory nil
  "Your copy of Kaggle-PANDA-1st-place-solution, with the weights.
nil means Kaggle-PANDA-1st-place-solution in the folder above the
tiles folder.  It is cloned there with git when it is missing."
  :type '(choice (const :tag "Next to the tiles folder" nil) directory))

(defcustom histopipe-pnd-holdout t
  "Non-nil grades each slide only with the models that never trained on it.
Keep it on for PANDA train slides, or the scores look better than
they are; turn it off for slides from elsewhere to use every model."
  :type 'boolean)

(defcustom histopipe-pnd-speed 'full
  "How much of the ensemble runs for each slide."
  :type '(choice (const :tag "Every model with 12-view TTA (minutes per slide)" full)
                 (const :tag "Every model, no TTA (under a minute)" no-tta)
                 (const :tag "One b1 and one b0 model, no TTA (seconds)" fast)))

(defcustom histopipe-pnd-threads nil
  "CPU threads for torch in pnd_predict.py; nil lets torch decide."
  :type '(choice (const :tag "torch default" nil) integer))

(defun histopipe--parent () (file-name-directory (directory-file-name (histopipe--tiles))))

(defun histopipe--pnd-csv () (expand-file-name "pnd_slides.csv" (histopipe--tiles)))

(defun histopipe--pnd-dir ()
  (file-name-as-directory
   (expand-file-name (or histopipe-pnd-directory
                         (expand-file-name "Kaggle-PANDA-1st-place-solution" (histopipe--parent))))))

(defun histopipe--pnd-script ()
  "Full path of pnd_predict.py, or a user error saying where to put it."
  (or (cl-find-if #'file-exists-p
                  (if histopipe-pnd-script
                      (list (expand-file-name histopipe-pnd-script))
                    (list (expand-file-name "pnd/pnd_predict.py" histopipe--directory)
                          (expand-file-name "pnd_predict.py" (histopipe--parent)))))
      (user-error "Cannot find pnd_predict.py; put it in %s or set `histopipe-pnd-script'"
                  (histopipe--parent))))

(defun histopipe--pnd-clone-step ()
  "Queue item that clones the PND repository, with its weights, when missing."
  (let ((dir (histopipe--pnd-dir)))
    (list "PND weights"
          (lambda ()
            (if (file-directory-p (expand-file-name "final_models" dir))
                (format "found in %s" dir)
              (when (file-exists-p (directory-file-name dir))
                (user-error "%s has no final_models folder; delete it or set `histopipe-pnd-directory'"
                            dir))
              (cons "cloning Kaggle-PANDA-1st-place-solution (about 350 MB)"
                    (list (histopipe--executable "git") "clone" "--depth" "1"
                          "https://github.com/kentaroy47/Kaggle-PANDA-1st-place-solution"
                          (directory-file-name dir))))))))

(defun histopipe--pnd-command (slides redo)
  "Argument list of pnd_predict.py for SLIDES (files, or the slides folder)."
  (append (list (histopipe--executable "python") (histopipe--pnd-script))
          slides
          (list "--pnd-dir" (directory-file-name (histopipe--pnd-dir))
                "--out" (histopipe--pnd-csv)
                "--train-csv" (expand-file-name histopipe-train-csv)
                "--pattern" histopipe-slide-pattern)
          (and histopipe-pnd-holdout '("--holdout"))
          (pcase histopipe-pnd-speed ('no-tta '("--no-tta")) ('fast '("--fast")))
          (and histopipe-pnd-threads (list "--threads" (number-to-string histopipe-pnd-threads)))
          (and redo '("--redo"))))

(defun histopipe--pnd-results ()
  "Hash table of slide id -> alist of its row in pnd_slides.csv."
  (histopipe--csv-table (histopipe--pnd-csv) "image_id"))

(defun histopipe--csv-table (file key)
  "Hash table of column KEY -> alist of that row of CSV FILE."
  (let ((table (make-hash-table :test #'equal)))
    (when (file-exists-p file)
      (with-temp-buffer
        (insert-file-contents file)
        (let* ((lines (split-string (buffer-string) "\r?\n" t))
               (header (histopipe--csv-fields (car lines))))
          (dolist (line (cdr lines))
            (let ((row (cl-mapcar #'cons header (histopipe--csv-fields line))))
              (puthash (cdr (assoc key row)) row table))))))
    table))

(defun histopipe--pnd-summary ()
  (let ((rows (hash-table-values (histopipe--pnd-results))))
    (histopipe--log "Finished: %d slides graded in %s%s" (length rows) (histopipe--pnd-csv)
                    (let ((known (cl-remove-if (lambda (r) (equal (cdr (assoc "isup_grade" r)) ""))
                                               rows)))
                      (if (null known) ""
                        (format "; %d of %d match the true ISUP grade"
                                (cl-count-if (lambda (r) (equal (cdr (assoc "isup_grade" r))
                                                                (cdr (assoc "pnd_isup" r))))
                                             known)
                                (length known)))))
    (when (get-buffer "*histopipe-status*")
      (with-current-buffer "*histopipe-status*"
        (histopipe--status-entries)
        (tabulated-list-print t)))))

(defun histopipe--pnd-read-options ()
  "Ask for the ensemble options; return non-nil to redo graded slides."
  (setq histopipe-pnd-speed
        (intern (completing-read "Speed: " '("full" "no-tta" "fast") nil t nil nil
                                 (symbol-name histopipe-pnd-speed)))
        histopipe-pnd-holdout
        (y-or-n-p "Only models that never trained on each slide (for PANDA train slides)? "))
  (y-or-n-p "Redo slides that are already graded? "))

(defun histopipe--pnd-steps (slides description redo)
  "Queue items that grade SLIDES (files, or the slides folder)."
  (let ((command (histopipe--pnd-command slides redo)))
    (list (histopipe--pnd-clone-step)
          (list "pnd" (lambda () (cons description command))))))

(defun histopipe--pnd-slide-steps (slide)
  "Queue items that grade SLIDE, again if it was graded before."
  (let ((file (or (histopipe--slide-file slide)
                  (user-error "No slide file for %s in %s" slide (histopipe--slides)))))
    (histopipe--pnd-steps (list file)
                          (format "PANDA ensemble (%s%s) on %s" histopipe-pnd-speed
                                  (if histopipe-pnd-holdout ", held-out models" "") slide)
                          t)))

(defun histopipe--pnd-run (slides description redo)
  (histopipe-run-steps (histopipe--pnd-steps slides description redo)
                       nil #'histopipe--pnd-summary))

;;;###autoload
(defun histopipe-pnd-predict-all (&optional ask)
  "Grade every slide with the PANDA 1st-place ensemble (pnd_predict.py).
Results go to pnd_slides.csv in the tiles folder and to the PND and
True columns of the status list; graded slides are skipped, so a
stopped run carries on where it left off.  The options are
`histopipe-pnd-speed' and `histopipe-pnd-holdout'; with a prefix
argument ASK, they are asked for and kept for this session."
  (interactive "P")
  (let ((redo (and ask (histopipe--pnd-read-options))))
    (unless (histopipe--slide-files)
      (user-error "No %s slides in %s" histopipe-slide-pattern (histopipe--slides)))
    (histopipe--pnd-run (list (directory-file-name (histopipe--slides)))
                        (format "PANDA ensemble (%s%s) on %d slides" histopipe-pnd-speed
                                (if histopipe-pnd-holdout ", held-out models" "")
                                (length (histopipe--slide-files)))
                        redo)))

;;;###autoload
(defun histopipe-pnd-predict-slide (slide &optional ask)
  "Grade SLIDE with the PANDA 1st-place ensemble.
It is regraded if it was graded before.  With a prefix argument
ASK, the options are asked for first, as in `histopipe-pnd-predict-all'."
  (interactive
   (list (or (and (derived-mode-p 'histopipe-status-mode) (tabulated-list-get-id))
             (completing-read "Slide: " (mapcar #'file-name-base (histopipe--slide-files)) nil t))
         current-prefix-arg))
  (when ask (histopipe--pnd-read-options))
  (histopipe-run-steps (histopipe--pnd-slide-steps slide) nil #'histopipe--pnd-summary))

;;;###autoload
(defun histopipe-pnd-results ()
  "Open pnd_slides.csv, the grades from the PANDA ensemble."
  (interactive)
  (unless (file-exists-p (histopipe--pnd-csv))
    (user-error "No grades yet; run `histopipe-pnd-predict-all' (C-c h p) first"))
  (find-file-other-window (histopipe--pnd-csv)))

;;;; Key map

;;;###autoload
(defvar histopipe-command-map
  (let ((map (make-sparse-keymap)))
    (define-key map (kbd "r") #'histopipe-run)
    (define-key map (kbd "t") #'histopipe-tile)
    (define-key map (kbd "e") #'histopipe-extract)
    (define-key map (kbd "c") #'histopipe-cluster)
    (define-key map (kbd "o") #'histopipe-slide-cluster)
    (define-key map (kbd "k") #'histopipe-stop)
    (define-key map (kbd "s") #'histopipe-status)
    (define-key map (kbd "v") #'histopipe-view-slide)
    (define-key map (kbd "d") #'histopipe-download-slides)
    (define-key map (kbd "D") #'histopipe-download-sample)
    (define-key map (kbd "u") #'histopipe-unpack-downloads)
    (define-key map (kbd "x") #'histopipe-parquet-to-csv)
    (define-key map (kbd "n") #'histopipe-name-clusters)
    (define-key map (kbd "V") #'histopipe-view-all)
    (define-key map (kbd "p") #'histopipe-pnd-predict-all)
    (define-key map (kbd "P") #'histopipe-pnd-results)
    map)
  "Keymap for histopipe commands; bind it to a prefix key.")
;;;###autoload
(fset 'histopipe-command-map histopipe-command-map)

(provide 'histopipe)
;;; histopipe.el ends here
