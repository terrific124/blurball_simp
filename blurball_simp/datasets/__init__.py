import logging
from omegaconf import DictConfig

from .tabletennis import TableTennis
from .tabletennis import get_video_clips as get_tabletennis_clips

log = logging.getLogger(__name__)

__dataset_factory = {
    "tabletennis": TableTennis,
    "tabletennis_inference": TableTennis,
}

__video_clip_factory = {
    "tabletennis": get_tabletennis_clips,
    "tabletennis_inference": get_tabletennis_clips,
}


def select_dataset(
    cfg: DictConfig,
):
    dataset_name = cfg["dataset"]["name"]
    if not dataset_name in __dataset_factory.keys():
        raise KeyError("unknown dataset_name: {}".format(dataset_name))
    return __dataset_factory[dataset_name](cfg)


def select_video_clips(
    cfg: DictConfig,
    targets,
):
    dataset_name = cfg["dataset"]["name"]
    if not dataset_name in __video_clip_factory.keys():
        raise KeyError("invalid dataset: {}".format(dataset_name))
    if len(targets) == 0:
        raise ValueError("targets is empty")
    video_clips = {}
    for target in targets:
        video_clips.update(
            __video_clip_factory[dataset_name](cfg, train_or_test=target)
        )
    return video_clips
