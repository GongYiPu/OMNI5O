"""Keep the preview and upstream Qwen Omni processors on the same media inputs."""
import inspect


def unpack_media(parts):
    if len(parts) == 3:
        return (*parts, {})
    audios, images, videos, options = parts
    return audios, images, videos, options


def process_prompt(processor, text, audios, images, videos, **kwargs):
    key = "audios" if "audios" in inspect.signature(processor.__call__).parameters else "audio"
    text = [p[0] if isinstance(p, list) else p for p in text]
    return processor(text=text, images=images, videos=videos, **{key: audios}, **kwargs)
