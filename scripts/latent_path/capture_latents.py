import os, json, sys, numpy as np, torch
os.environ.setdefault("HF_HOME", "/Users/ahmed/.worktrees/caliper/scratch/site-latent-path/hf")
from diffusers import StableDiffusionPipeline
from PIL import Image
gen_dev = sys.argv[1]  # cpu or mps
out = "/Users/ahmed/.worktrees/caliper/scratch/site-latent-path/run" + ("" if gen_dev == "cpu" else "-" + gen_dev)
os.makedirs(out, exist_ok=True)
pipe = StableDiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5",
    revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14", variant="fp16", torch_dtype=torch.float16,
    safety_checker=None, requires_safety_checker=False).to("mps")
print(type(pipe.scheduler).__name__, flush=True)
cap = []
def hook(mod, args, kwargs):
    s = args[0] if args else kwargs["sample"]
    t = args[1] if len(args) > 1 else kwargs["timestep"]
    cap.append((s[:1].detach().float().cpu().numpy()[0].copy(), int(t)))
pipe.unet.register_forward_pre_hook(hook, with_kwargs=True)
g = torch.Generator(gen_dev).manual_seed(42)
lat = pipe("a coral reef, underwater photograph, soft light", num_inference_steps=50, guidance_scale=7.5,
           generator=g, output_type="latent").images
print("evals", len(cap), flush=True)
np.save(f"{out}/latents.npy", np.stack([c[0] for c in cap]))
json.dump([c[1] for c in cap], open(f"{out}/timesteps.json", "w"))
np.save(f"{out}/final_latent.npy", lat.float().cpu().numpy())
vae = pipe.vae.to(torch.float32)
with torch.no_grad():
    img = vae.decode(lat.float() / vae.config.scaling_factor).sample
img = ((img / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
Image.fromarray(img).save(f"{out}/final.png")
Image.fromarray(img).resize((128, 128), Image.LANCZOS).save(f"{out}/final128.png")
print("done", flush=True)
