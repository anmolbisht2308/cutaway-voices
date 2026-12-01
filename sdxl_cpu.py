"""SDXL base + SDXL-Lightning 4-step UNet on CPU (open weights: SDXL OpenRAIL++, Lightning OpenRAIL++).
usage: python sdxl_cpu.py prompts.json shard nshards takes outdir
prompts.json: {"style": "...", "neg": "...", "w":1344, "h":768, "items":[{"id":"I01","p":"...","seed":1}]}"""
import sys, os, json, time, torch
from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel, EulerDiscreteScheduler
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
src, shard, n, takes, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
os.makedirs(out, exist_ok=True); torch.set_num_threads(os.cpu_count())
J = json.load(open(src)); items = [x for i, x in enumerate(J["items"]) if i % n == shard]
if not items: sys.exit(0)
base = "stabilityai/stable-diffusion-xl-base-1.0"
unet = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(base, subfolder="unet"))
unet.load_state_dict(load_file(hf_hub_download("ByteDance/SDXL-Lightning", "sdxl_lightning_4step_unet.safetensors")))
pipe = StableDiffusionXLPipeline.from_pretrained(base, unet=unet, torch_dtype=torch.float32, variant="fp16", use_safetensors=True)
pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
pipe.set_progress_bar_config(disable=True)
W, H = J.get("w", 1344), J.get("h", 768)
for it in items:
    for t in range(takes):
        f = f"{out}/{it['id']}_t{t+1}.jpg"
        t0 = time.time(); g = torch.Generator().manual_seed(int(it.get("seed", 1)) * 100 + t)
        img = pipe(prompt=it["p"] + ", " + J["style"], negative_prompt=None, num_inference_steps=4, guidance_scale=0,
                   width=it.get("w", W), height=it.get("h", H), generator=g).images[0]
        img.save(f, quality=93); print(f, round(time.time() - t0, 1), "s", flush=True)
