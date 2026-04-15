import torch
from .blurball import BlurBall

__factory = {
    "blurball": BlurBall,
}


def build_model(cfg):
    model_name = cfg["model"]["name"]
    if not model_name in __factory.keys():
        raise KeyError("invalid model: {}".format(model_name))
    if model_name == "blurball":
        model = __factory[model_name](cfg["model"])
    else:
        raise KeyError("invalid model: {}".format(model_name))
    if "init_weights_path" in cfg["model"].keys():
        model.load_state_dict(
            torch.load(cfg["model"]["init_weights_path"])["model_state_dict"]
        )

    return model
