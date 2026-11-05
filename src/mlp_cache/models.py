"""Everything the cache needs to know about a model lives here.

To support another model, make `decoder_layers` return its layer list and make
sure each layer has `.mlp` and `.post_attention_layernorm`.
"""
from __future__ import annotations

import hashlib

import torch


def decoder_layers(model) -> torch.nn.ModuleList:
    inner = model.model
    return inner.language_model.layers if hasattr(inner, "language_model") else inner.layers


def token_modality(model, input_ids: torch.Tensor) -> torch.Tensor:
    """Return 1 for image and video placeholder tokens and 0 for all others.

    Generated tokens are always 0, even when a special token id happens to match.
    """
    if input_ids.shape[1] == 1:
        return torch.zeros_like(input_ids, dtype=torch.uint8).reshape(-1)
    image = getattr(model.config, "image_token_id", None)
    video = getattr(model.config, "video_token_id", None)
    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for token in (image, video):
        if token is not None:
            mask |= input_ids == token
    return mask.to(torch.uint8).reshape(-1)


BASE_MODEL = "Qwen/Qwen3.5-9B"
BASE_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
SAMPLING = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, repetition_penalty=1.0, num_beams=1, use_cache=True)
PRESENCE_PENALTY = 1.5
REPEAT_SEEDS = (11, 22, 33)


def question_seed(repeat: int, question_id: str) -> int:
    value = f"qwen35-sampled-v1\0{REPEAT_SEEDS[repeat - 1]}\0{question_id}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big") & ((1 << 63) - 1)


class GeneratedPresencePenalty:
    """Subtract a fixed penalty from tokens already generated, ignoring the prompt."""

    def __init__(self, prompt_length: int, penalty: float = PRESENCE_PENALTY) -> None:
        self.prompt_length = prompt_length
        self.penalty = penalty

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        seen = torch.zeros_like(scores, dtype=torch.bool)
        seen.scatter_(1, input_ids[:, self.prompt_length :], True)
        return scores - self.penalty * seen.to(scores.dtype)


def load_model(model: str = BASE_MODEL, *, device="cuda:0"):
    """Load a model in BF16. The published tables are bound to BASE_REVISION."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    revision = BASE_REVISION if model == BASE_MODEL else None
    loaded = AutoModelForImageTextToText.from_pretrained(
        model, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": device}
    ).eval()
    return loaded, AutoProcessor.from_pretrained(model, revision=revision)


def set_deterministic() -> None:
    """Match the settings used to record the paper's outputs. Slows inference down."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


@torch.inference_mode()
def generate(model, processor, question: str, *, image=None, max_new_tokens=64, repeat=1, question_id="example") -> list[int]:
    """Answer one question with the sampling profile used in the paper."""
    from transformers import LogitsProcessorList

    content = [{"type": "text", "text": question}]
    if image is not None:
        from PIL import Image

        with Image.open(image) as opened:
            content.insert(0, {"type": "image", "image": opened.convert("RGB")})
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    ).to(model.device)
    if hasattr(model.model, "rope_deltas"):
        model.model.rope_deltas = None
    prompt = inputs["input_ids"].shape[1]
    torch.manual_seed(question_seed(repeat, question_id))
    output = model.generate(
        **inputs,
        **SAMPLING,
        max_new_tokens=max_new_tokens,
        logits_processor=LogitsProcessorList([GeneratedPresencePenalty(prompt)]),
    )
    return output[0, prompt:].tolist()
