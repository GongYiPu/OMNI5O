from .avqa import AVQADataset, MultiModalQADataset, avqa_reward

try:
    from .videor1 import VideoR1Dataset, video_r1_reward
except ModuleNotFoundError as _videor1_err:
    _err = _videor1_err

    def _missing_videor1(*_args, **_kwargs):
        raise ModuleNotFoundError(
            "VideoR1Dataset requires optional dependencies (datasets, rouge_score)"
        ) from _err

    VideoR1Dataset = _missing_videor1  # type: ignore[assignment]
    video_r1_reward = _missing_videor1  # type: ignore[assignment]

__all__ = [
    "AVQADataset",
    "MultiModalQADataset",
    "VideoR1Dataset",
    "avqa_reward",
    "video_r1_reward",
]
