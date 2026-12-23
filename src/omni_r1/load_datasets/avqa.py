import json
import os
from pathlib import Path as pth

from torch.utils.data import Dataset

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an expert audio understanding assistant. "
    "Listen carefully and answer multiple-choice questions. "
    "Always think step by step inside <think> tags, "
    "then give the final answer letter inside <answer> tags."
)

# GRPO baseline prompt: only <think> + <answer>
QUESTION_TEMPLATE_BASELINE = (
    "Listen to the audio carefully and answer the following "
    "multiple-choice question.\n\n"
    "Question: {Question}\n\n"
    "First, reason step by step inside <think> ... </think> tags.\n"
    "Then output ONLY the letter (A, B, C, …) of the correct answer "
    "inside <answer> ... </answer> tags.\n\n"
    "Example format:\n"
    "<think>\nYour reasoning here.\n</think>\n"
    "<answer>B</answer>"
)

# Audio-SR1 prompt: <description> + <think> + <answer>
QUESTION_TEMPLATE = (
    "Listen to the audio carefully and answer the following "
    "multiple-choice question.\n\n"
    "Question: {Question}\n\n"
    "First, describe what you hear in the audio inside <description> ... </description> tags — "
    "key sounds, speech content, music, speakers, duration, etc. Be specific enough that "
    "someone who hasn't heard the audio could answer the question from your description alone.\n"
    "Then reason step by step inside <think> ... </think> tags.\n"
    "Finally, output ONLY the letter (A, B, C, …) of the correct answer "
    "inside <answer> ... </answer> tags.\n\n"
    "Example format:\n"
    "<description>\nI hear two people having a conversation in English. A man asks about food, a woman responds she wants more. Background is quiet.\n</description>\n"
    "<think>\nYour reasoning here.\n</think>\n"
    "<answer>B</answer>"
)

STAGE2_USER_TEMPLATE = (
    "Based on the following audio description, answer the multiple-choice question.\n\n"
    "Audio description:\n{description}\n\n"
    "Question: {Question}\n\n"
    "Reason briefly inside <think> ... </think> tags, then output ONLY the letter "
    "(A, B, C, …) of the correct answer inside <answer> ... </answer> tags.\n\n"
    "Example format:\n"
    "<think>\nYour reasoning here.\n</think>\n"
    "<answer>B</answer>"
)

# Image / video counterparts of the audio templates above. Same
# <description>/<think>/<answer> protocol, so every reward applies unchanged.

IMAGE_SYSTEM_PROMPT = (
    "You are an expert image understanding assistant. "
    "Look carefully and answer multiple-choice questions. "
    "Always think step by step inside <think> tags, "
    "then give the final answer letter inside <answer> tags."
)

IMAGE_QUESTION_TEMPLATE_BASELINE = (
    "Look at the image carefully and answer the following "
    "multiple-choice question.\n\n"
    "Question: {Question}\n\n"
    "First, reason step by step inside <think> ... </think> tags.\n"
    "Then output ONLY the letter (A, B, C, …) of the correct answer "
    "inside <answer> ... </answer> tags.\n\n"
    "Example format:\n"
    "<think>\nYour reasoning here.\n</think>\n"
    "<answer>B</answer>"
)

IMAGE_QUESTION_TEMPLATE = (
    "Look at the image carefully and answer the following "
    "multiple-choice question.\n\n"
    "Question: {Question}\n\n"
    "First, describe what you see in the image inside <description> ... </description> tags — "
    "key objects and their attributes, counts, spatial layout, visible text, numbers, chart or "
    "diagram content, etc. Be specific enough that someone who hasn't seen the image could "
    "answer the question from your description alone.\n"
    "Then reason step by step inside <think> ... </think> tags.\n"
    "Finally, output ONLY the letter (A, B, C, …) of the correct answer "
    "inside <answer> ... </answer> tags.\n\n"
    "Example format:\n"
    "<description>\nA bar chart of yearly sales from 2019 to 2022. The 2021 bar is the tallest, at about 40 (thousand units). The 2019 bar is the shortest.\n</description>\n"
    "<think>\nYour reasoning here.\n</think>\n"
    "<answer>B</answer>"
)

IMAGE_STAGE2_USER_TEMPLATE = (
    "Based on the following image description, answer the multiple-choice question.\n\n"
    "Image description:\n{description}\n\n"
    "Question: {Question}\n\n"
    "Reason briefly inside <think> ... </think> tags, then output ONLY the letter "
    "(A, B, C, …) of the correct answer inside <answer> ... </answer> tags.\n\n"
    "Example format:\n"
    "<think>\nYour reasoning here.\n</think>\n"
    "<answer>B</answer>"
)

VIDEO_SYSTEM_PROMPT = (
    "You are an expert video understanding assistant. "
    "Watch carefully and answer multiple-choice questions. "
    "Always think step by step inside <think> tags, "
    "then give the final answer letter inside <answer> tags."
)

VIDEO_QUESTION_TEMPLATE_BASELINE = (
    "Watch the video carefully and answer the following "
    "multiple-choice question.\n\n"
    "Question: {Question}\n\n"
    "First, reason step by step inside <think> ... </think> tags.\n"
    "Then output ONLY the letter (A, B, C, …) of the correct answer "
    "inside <answer> ... </answer> tags.\n\n"
    "Example format:\n"
    "<think>\nYour reasoning here.\n</think>\n"
    "<answer>B</answer>"
)

VIDEO_QUESTION_TEMPLATE = (
    "Watch the video carefully and answer the following "
    "multiple-choice question.\n\n"
    "Question: {Question}\n\n"
    "First, describe what happens in the video inside <description> ... </description> tags — "
    "the scene, key people and objects, actions and events in temporal order, state changes, "
    "on-screen text, and any speech or sounds, etc. Be specific enough that someone who hasn't "
    "watched the video could answer the question from your description alone.\n"
    "Then reason step by step inside <think> ... </think> tags.\n"
    "Finally, output ONLY the letter (A, B, C, …) of the correct answer "
    "inside <answer> ... </answer> tags.\n\n"
    "Example format:\n"
    "<description>\nIn a kitchen, a woman cracks two eggs into a bowl, whisks them, then pours the mixture into a pan. Near the end the camera cuts to a close-up of the pan.\n</description>\n"
    "<think>\nYour reasoning here.\n</think>\n"
    "<answer>B</answer>"
)

VIDEO_STAGE2_USER_TEMPLATE = (
    "Based on the following video description, answer the multiple-choice question.\n\n"
    "Video description:\n{description}\n\n"
    "Question: {Question}\n\n"
    "Reason briefly inside <think> ... </think> tags, then output ONLY the letter "
    "(A, B, C, …) of the correct answer inside <answer> ... </answer> tags.\n\n"
    "Example format:\n"
    "<think>\nYour reasoning here.\n</think>\n"
    "<answer>B</answer>"
)

PROMPTS = {
    "audio": {"system": SYSTEM_PROMPT, "baseline": QUESTION_TEMPLATE_BASELINE,
              "sr1": QUESTION_TEMPLATE, "stage2": STAGE2_USER_TEMPLATE},
    "image": {"system": IMAGE_SYSTEM_PROMPT, "baseline": IMAGE_QUESTION_TEMPLATE_BASELINE,
              "sr1": IMAGE_QUESTION_TEMPLATE, "stage2": IMAGE_STAGE2_USER_TEMPLATE},
    "video": {"system": VIDEO_SYSTEM_PROMPT, "baseline": VIDEO_QUESTION_TEMPLATE_BASELINE,
              "sr1": VIDEO_QUESTION_TEMPLATE, "stage2": VIDEO_STAGE2_USER_TEMPLATE},
}
MODALITIES = tuple(PROMPTS)

# Per-element vision budget read by qwen_omni_utils (defaults = Video-R1 training:
# <=16 frames at 128*28*28 px). Deliberately not named VIDEO_MAX_PIXELS, which
# qwen_omni_utils itself reads as a total-pixel budget.
IMAGE_MAX_PIXELS = int(os.getenv("IMAGE_MAX_PIXELS", 512 * 28 * 28))
VIDEO_FRAME_MAX_PIXELS = int(os.getenv("VIDEO_FRAME_MAX_PIXELS", 128 * 28 * 28))
VIDEO_MAX_FRAMES = int(os.getenv("VIDEO_MAX_FRAMES", 16))


def infer_modality(item: dict) -> str:
    """audio | image | video: explicit `modality` / `data_type`, else the media path key."""
    modality = item.get("modality") or item.get("data_type")
    if modality in MODALITIES:
        return modality
    for m in MODALITIES:
        if item.get(f"{m}_path"):
            return m
    return "audio"  # legacy AVQA records


def media_element(modality: str, path: str) -> dict:
    """User-content element for one media file, as consumed by process_mm_info."""
    if modality == "image":
        return {"type": "image", "image": path, "max_pixels": IMAGE_MAX_PIXELS}
    if modality == "video":
        return {"type": "video", "video": path,
                "max_pixels": VIDEO_FRAME_MAX_PIXELS, "max_frames": VIDEO_MAX_FRAMES}
    return {"type": "audio", "audio": f"file://{path}"}


class MultiModalQADataset(Dataset):
    """Multiple-choice QA loader (audio / image / video) for Omni-R1 GRPO training.

    Records follow the AVQA format ({id, question, answer, solution, ...}) plus
    a media path: `audio_path` / `image_path` / `video_path` (or `media_path`
    with an explicit `modality`). Video records may set `use_audio_in_video:
    true` to also feed the video's own audio track (audio-visual QA).
    """

    def __init__(
        self,
        dataset_path: str,
        split: str = "train",
        max_samples: int = 0,
        use_sr1: bool = True,
    ):
        base = pth(dataset_path).resolve()

        if base.suffix == ".json":
            json_path = base
            self.data_root = base.parent
        else:
            json_path = base / f"{split}.json"
            self.data_root = base

        if not json_path.exists():
            raise FileNotFoundError(
                f"MultiModalQADataset: metadata file not found at {json_path}."
            )

        with open(json_path, "r", encoding="utf-8") as f:
            records = json.load(f)

        if max_samples and max_samples > 0:
            records = records[:max_samples]

        self.records = records
        self.use_sr1 = use_sr1

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        item = self.records[idx]

        modality = infer_modality(item)
        media_abs = str(self.data_root / (item.get(f"{modality}_path") or item["media_path"]))
        question = item["question"]

        prompts = PROMPTS[modality]
        sys_prompt = prompts["system"]
        template = prompts["sr1"] if self.use_sr1 else prompts["baseline"]
        user_text = template.format(Question=question)

        prompt = [
            {
                "role": "system",
                "content": [{"type": "text", "text": sys_prompt}],
            },
            {
                "role": "user",
                "content": [
                    media_element(modality, media_abs),
                    {"type": "text", "text": user_text},
                ],
            }
        ]

        sample = {
            "prompt": prompt,
            "data_type": modality,
            "modality": modality,
            "problem_type": "multiple choice",
            "problem": question,
            "problem_id": item.get("id", f"{'avqa' if modality == 'audio' else modality}-{idx:06d}"),
            "solution": item["solution"],
            "answer": item["answer"],
            "answer_full": item.get("answer_full", item["answer"]),
            "media_path": media_abs,
            "use_audio_in_video": modality == "video" and bool(item.get("use_audio_in_video", False)),
            "duration": item.get("duration", 0.0),
        }
        if modality == "audio":
            sample["audio_path"] = media_abs  # legacy key
        return sample


# Backward-compatible name: the audio-only AVQA loader this class generalizes.
AVQADataset = MultiModalQADataset


# ---------------------------------------------------------------------------
def avqa_reward(question_type: str, output_ans: str, gt_ans: str, **kwargs) -> float:
    return 1.0 if output_ans.strip().upper() == gt_ans.strip().upper() else 0.0
