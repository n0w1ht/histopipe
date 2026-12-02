DEFAULTS = {"input_size": 224, "num_samples": 1000}
def prepare_encoder(model_name, *, use_cpu):
    return ("encoder", model_name, use_cpu)
def prepare_loader(tile_paths, **kwargs):
    assert tile_paths
    return kwargs
