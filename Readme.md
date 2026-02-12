# 🎬 Wan 2.2 Video Generation — Google Colab Setup (T4 Compatible)

This repository provides a **clean and optimized setup** to run smaller **Wan 2.2 Animate / T2V models** on **Google Colab (T4 GPU)**.
The configuration focuses on **low VRAM usage**, stability, and fast deployment.

---

## 🚀 Overview

Wan 2.2 is a powerful video diffusion framework capable of generating animations from text prompts.
However, large models like **Wan2.2-Animate-14B** require very high VRAM and are **not suitable for Colab T4**.

This repo uses:

* ✅ Smaller WAN models (7B / 3B)
* ✅ FP16 inference
* ✅ CPU Offloading
* ✅ Memory-efficient attention

---

## 🧠 Recommended Models (Colab T4)

| Model              | VRAM Usage  | Stability                 |
| ------------------ | ----------- | ------------------------- |
| Wan2.2-T2V-3B      | ⭐ Low       | ✅ Very Stable             |
| Wan2.2-Animate-7B  | ⚠️ Medium   | ✅ Works with optimization |
| Wan2.2-Animate-14B | ❌ Too Heavy | Not Recommended           |

---

## 📦 Installation

Run the following cells in Google Colab:

```bash
pip install -U diffusers transformers accelerate modelscope imageio imageio-ffmpeg
```

(Optional but recommended for speed)

```bash
pip install xformers
```

---

## 📥 Download Model

Example: Download WAN 7B model

```bash
modelscope download --model Wan-AI/Wan2.2-Animate-7B
```

The model will download into:

```
/content/Wan-AI/
```

---

## ⚙️ Loading the Pipeline

```python
import torch
from diffusers import WanPipeline

model_path = "/content/Wan-AI/Wan2.2-Animate-7B"

pipe = WanPipeline.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True
)

pipe.enable_model_cpu_offload()
pipe.enable_attention_slicing()
```

---

## 🎥 Generate Animation

```python
prompt = "A cinematic cat flying in space, high quality, detailed"

result = pipe(
    prompt,
    num_frames=16,
    guidance_scale=5.0
)

frames = result.frames[0]
print(len(frames))
```

---

## 💾 Save Video

```python
import imageio

imageio.mimsave(
    "output.mp4",
    frames,
    fps=8
)
```

---

## 🧹 Cleaning Disk Space

To remove downloaded models:

```bash
rm -rf /content/Wan-AI
```

Check disk usage:

```bash
du -h /content | sort -rh |
```

