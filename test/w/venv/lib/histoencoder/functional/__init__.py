import os
def save_features(*, output_dir, loader, encoder, num_blocks, avg_pool, overwrite, verbose):
    with open(os.environ["LOGF"], "a") as f:
        f.write(f"SAVE_FEATURES {output_dir} {encoder} {num_blocks} {avg_pool} {loader['batch_size']}\n")
    open(os.path.join(output_dir, "features.parquet"), "w").close()
