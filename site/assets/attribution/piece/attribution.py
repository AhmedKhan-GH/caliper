"""Word attribution for Stable Diffusion 1.5, after DAAM (Tang et al., ACL 2023).

In generate.py, wrap the call of the pipeline:

    with WordAttribution(pipe, prompt):
        image = pipe(prompt, num_inference_steps=50).images[0]

After each U-Net evaluation it publishes `attribution.maps` (words, 64, 64)
and `attribution.image` (512, 512, 4).
"""
import math
from contextlib import AbstractContextManager
from types import MethodType

import torch
import torch.nn.functional as F
from caliper.interp import publish

LATENT_HW = 4096  # 64 by 64 for SD 1.5 at 512 pixels
SKIPPED_FACTOR = 8  # DAAM skips the 8 by 8 mid block


def factor_of(side):
    return int(math.sqrt(LATENT_HW // (side * side)))


def daam_global(sums):
    """DAAM heat map from per-layer sums (heads, tokens, side, side)."""
    side_out = int(math.sqrt(LATENT_HW))
    merges = []
    for value in sums.values():
        if factor_of(value.shape[-1]) == SKIPPED_FACTOR:
            continue
        for head in value:
            heat = head.unsqueeze(1)
            # Clamping removes the bicubic undershoot.
            heat = F.interpolate(heat, size=(side_out, side_out), mode="bicubic")
            merges.append(heat.clamp_(min=0))
    return torch.stack(merges, dim=0).mean(0)[:, 0]


class WordAttribution(AbstractContextManager):
    def __init__(self, pipe, prompt):
        self.pipe, self.step = pipe, pipe.scheduler.step
        self.sums, self.undo, self.handles = {}, [], []
        tokenized = pipe.tokenizer(prompt, padding="max_length", max_length=77,
                                   truncation=True, return_tensors="pt")
        self.valid = int(tokenized.attention_mask.sum())
        ids = tokenized.input_ids[0].tolist()[: self.valid]
        tokens = [pipe.tokenizer.decode([t]) for t in ids]
        # A word is a token between SOS and EOS that holds a letter or a digit.
        self.words = [i for i, text in enumerate(tokens)
                      if 0 < i < self.valid - 1 and any(c.isalnum() for c in text)]

    def __enter__(self):
        from diffusers.models.attention_processor import AttnProcessor

        pipe = self.pipe
        for name, module in pipe.unet.named_modules():
            if not name.endswith("attn2"):
                continue
            original = module.get_attention_scores
            self.undo.append((module, module.processor, original))

            def scores(attn, query, key, attention_mask=None, *, path=name,
                       delegate=original):
                probabilities = delegate(query, key, attention_mask)
                heads = attn.heads
                batch, pixels, context = probabilities.shape
                side = math.isqrt(pixels)
                if batch != 2 * heads or context != 77 or side * side != pixels:
                    shape = tuple(probabilities.shape)
                    raise ValueError(f"{path}: unexpected attention shape {shape}")
                # The second block of heads is the prompt. Add it to the running sum.
                conditional = probabilities.detach()[heads:, :, : self.valid].float()
                maps = conditional.permute(0, 2, 1)
                maps = maps.reshape(heads, self.valid, side, side)
                self.sums[path] = self.sums.get(path, 0) + maps
                return probabilities

            module.set_processor(AttnProcessor())
            module.get_attention_scores = MethodType(scores, module)
        if len(self.undo) != 16:
            self.__exit__(None, None, None)
            raise ValueError("Expected 16 cross-attention layers in the SD 1.5 U-Net")

        def evaluated(*_args):
            # Published together with the image of the same evaluation, below.
            self.maps = daam_global(self.sums)[self.words]

        def scheduler_step(model_output, timestep, sample, *args, **kwargs):
            # The clean image estimate x0 before the update.
            alpha = pipe.scheduler.alphas_cumprod[int(timestep)]
            alpha = alpha.to(device=sample.device, dtype=torch.float32)
            noise = (1 - alpha).sqrt() * model_output.float()
            clean = (sample.float() - noise) / alpha.sqrt()
            latents = clean.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor
            image = pipe.vae.decode(latents, return_dict=False)[0]
            image = (image.float() / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 0)
            rgba = torch.cat([image, torch.ones_like(image[..., :1])], dim=-1)
            publish("attribution.image", (rgba * 255).round().to(torch.uint8))
            publish("attribution.maps", self.maps)
            return self.step(model_output, timestep, sample, *args, **kwargs)

        self.handles.append(pipe.unet.register_forward_hook(evaluated))
        pipe.scheduler.step = scheduler_step
        return self

    def __exit__(self, *_exc):
        for handle in self.handles:
            handle.remove()
        for module, processor, scores in self.undo:
            module.set_processor(processor)
            module.get_attention_scores = scores
        self.pipe.scheduler.step = self.step
        return False
