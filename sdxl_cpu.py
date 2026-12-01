"""SDXL base + SDXL-Lightning 4-step UNet on CPU (open weights: SDXL OpenRAIL++, Lightning OpenRAIL++).
usage: python sdxl_cpu.py prompts.json shard nshards takes outdir
prompts.json: {"style": "...", "w":1216, "h":704, "items":[{"id":"I01","p":"...","seed":1}]}  (style is PREPENDED; keep total < 77 CLIP tokens)"""
import sys, os, json, time, gc, torch
from accelerate import init_empty_weights
from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel, EulerDiscreteScheduler
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
src, shard, n, takes, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
os.makedirs(out, exist_ok=True); torch.set_num_threads(os.cpu_count())
J = json.load(open(src)); items = [x for i, x in enumerate(J["items"]) if i % n == shard]
if not items: sys.exit(0)
base = "stabilityai/stable-diffusion-xl-base-1.0"
with init_empty_weights():
    unet = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(base, subfolder="unet"))
sd = load_file(hf_hub_download("ByteDance/SDXL-Lightning", "sdxl_lightning_4step_unet.safetensors"))
unet.load_state_dict(sd, assign=True); del sd; gc.collect()
unet = unet.to(torch.float32); gc.collect()
pipe = StableDiffusionXLPipeline.from_pretrained(base, unet=unet, torch_dtype=torch.float32, variant="fp16", use_safetensors=True)
pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
pipe.set_progress_bar_config(disable=True)
EMB = {}
with torch.inference_mode():
    for it in items:
        p = J["style"] + ", " + it["p"]
        pe, _, pp, _ = pipe.encode_prompt(prompt=p, prompt_2=p, device="cpu", num_images_per_prompt=1, do_classifier_free_guidance=False)
        EMB[it["id"]] = (pe, pp)
pipe.text_encoder = None; pipe.text_encoder_2 = None; gc.collect()
W, H = J.get("w", 1216), J.get("h", 704)
for it in items:
    for t in range(takes):
        f = f"{out}/{it['id']}_t{t+1}.jpg"
        t0 = time.time(); g = torch.Generator().manual_seed(int(it.get("seed", 1)) * 100 + t)
        with torch.inference_mode():
            img = pipe(prompt_embeds=EMB[it["id"]][0], pooled_prompt_embeds=EMB[it["id"]][1], num_inference_steps=4, guidance_scale=0,
                       width=it.get("w", W), height=it.get("h", H), generator=g).images[0]
        img.save(f, quality=93); print(f, round(time.time() - t0, 1), "s", flush=True)
