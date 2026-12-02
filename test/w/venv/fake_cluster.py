# Stands in for histopipe--cluster-script and histopipe--slide-cluster-script.
import json, os, sys
args = sys.argv[1:]
with open(os.environ["LOGF"], "a") as f:
    f.write(("OWN " if args[0] == "own" else "CLUSTER ") + " ".join(args[1:]) + "\n")
if args[0] == "own":
    open(os.path.join(args[1], "slide_clusters.parquet"), "w").close()
    sys.exit(0)
tiles, mode, ks, targets = args[1], args[2], args[3], args[4:]
dirs = sorted(os.path.join(tiles, d) for d in os.listdir(tiles)
              if os.path.exists(os.path.join(tiles, d, "features.parquet")))
if mode in ("fit", "adopt"):
    open(os.path.join(tiles, "cluster_model.npz"), "w").close()
    with open(os.path.join(tiles, "cluster_model.json"), "w") as f:
        json.dump({"columns": [f"n_clusters={k}" for k in ks.split(",")]}, f)
if mode == "fit" or targets == ["--all"]:
    targets = dirs
elif targets == ["--missing"]:
    targets = [d for d in dirs if not os.path.exists(os.path.join(d, "clusters.parquet"))]
else:
    targets = [os.path.join(tiles, t) for t in targets]
for d in targets:
    open(os.path.join(d, "clusters.parquet"), "w").close()
print(f"clustered {len(targets)} slides")
