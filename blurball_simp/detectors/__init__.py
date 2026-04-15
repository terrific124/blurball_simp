from .blurball_detector import BlurBallDetector

__factory = {
    "blurball": BlurBallDetector,
    "blurball_se": BlurBallDetector,
    "blurball_eca": BlurBallDetector,
}


def build_detector(cfg, model=None):
    detector_name = cfg["detector"]["name"]
    if not detector_name in __factory.keys():
        raise KeyError("invalid detector: {}".format(detector_name))
    return __factory[detector_name](cfg, model=model)
