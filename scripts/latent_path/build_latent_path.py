import json, sys, numpy as np
from pathlib import Path
# Usage: build_latent_path.py OUT_JSON RUN_FOLDER (the folder that capture_latents.py wrote)
out = sys.argv[1]
run = sys.argv[2]
L = np.load(f"{run}/latents.npy").astype(np.float64)       # 51 x 4 x 64 x 64
ts = json.load(open(f"{run}/timesteps.json"))
scene = json.load(open(Path(__file__).resolve().parents[2] / "site/assets/diffusion/scene.json"))
steps = scene["metadata"]["steps"]
assert [s["timestep"] for s in steps] == ts, "timesteps differ from scene.json"
Z = L.reshape(51, -1)
Zc = Z - Z.mean(0)
U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
var = (S**2) / (S**2).sum()
P = U[:, :3]  # whitened scores: each component has unit variance (sklearn PCA(whiten=True) up to a constant)
# fix the sign of each component so the path starts at negative PC values (deterministic)
for k in range(3):
    if P[-1, k] < P[0, k]: P[:, k] *= -1
scale = np.abs(P).max()
Pn = P / scale
pts = [[round(float(Pn[i, 0]), 4), round(float(Pn[i, 1]), 4), round(float(Pn[i, 2]), 4), steps[i]["evaluation"], steps[i]["inference_step"], steps[i]["timestep"]] for i in range(51)]
doc = {
 "schema_version": 2,
 "source": "Real U-Net input latents (4x64x64, 51 evaluations) of the Stable Diffusion run in scene.json: stable-diffusion-v1-5/stable-diffusion-v1-5 revision 451f4fe16113bff5a5d2269ed5ad43b0592e9a14, fp16, prompt 'a coral reef, underwater photograph, soft light', seed 42 (CPU generator), PNDM, 50 steps, guidance 7.5, rerun with diffusers 0.43.0 and torch 2.15.0 on MPS",
 "method": "Each latent was flattened to 16384 values. The 51 x 16384 matrix was centred per dimension and decomposed with SVD. Each point is the whitened score on one of the first three principal components (U[:, :3], so each axis has equal variance, as PCA(whiten=True) in scikit-learn). One shared factor scales the largest absolute score to 1. The variance explained is that of the unwhitened components.",
 "variance_explained": [round(float(v), 5) for v in var[:3]],
 "axes": ["PC1", "PC2", "PC3"],
 "whitened": True,
 "point_fields": ["x", "y", "z", "evaluation", "inference_step", "timestep"],
 "score_scale": round(float(scale), 4),
 "points": pts,
}
json.dump(doc, open(out, "w"), separators=(",", ":"))
print(var[:3], var[:3].sum())
