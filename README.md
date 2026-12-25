<!-- SECOURSES:START -->
<div align="center">

# HiDream-I1 NF4 App: Text to Image in 4-bit on Your Own GPU

**A Gradio app for HiDream-I1 in NF4 4-bit form, with the Fast, Dev and Full models, custom resolutions, several images per run and an int8 LLaMA option.**

<a href="https://www.patreon.com/posts/126589906"><img src="https://img.shields.io/badge/Patreon-Get%20the%20files-F96854?style=for-the-badge&amp;logo=patreon&amp;logoColor=white" alt="HiDream NF4 Gradio App: 1-Click Installer for Windows &amp; Cloud"></a>
<a href="https://furkangozukara.com/apps/hidream-nf4-gradio-app-1-click-installer-for-windows-cloud/"><img src="https://img.shields.io/badge/Guide-furkangozukara.com-0EA5E9?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Guide on furkangozukara.com"></a>
<a href="https://www.youtube.com/@SECourses"><img src="https://img.shields.io/badge/YouTube-SECourses-C50C0C?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" alt="SECourses video tutorial on YouTube"></a>
<a href="https://discord.com/servers/software-engineering-courses-secourses-772774097734074388"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=for-the-badge&amp;logo=discord&amp;logoColor=white" alt="SECourses Discord community"></a>

</div>

> [!IMPORTANT]
> **This copy is made for SECourses Patreon members.** Get the 1-click installer, the files and every update from this Patreon post: **[HiDream NF4 Gradio App: 1-Click Installer for Windows & Cloud](https://www.patreon.com/posts/126589906)**
>
> Not a member, or have a question about the SECourses files? Ask me through [the About page of furkangozukara.com](https://furkangozukara.com/about/).
>
> Original project: [hykilpikonna/HiDream-I1-nf4](https://github.com/hykilpikonna/HiDream-I1-nf4)

HiDream-I1 is an open text-to-image model with a LLaMA text encoder. The NF4 version in this repository is the work of [hykilpikonna/HiDream-I1-nf4](https://github.com/hykilpikonna/HiDream-I1-nf4). It stores the weights in 4-bit, so it needs much less VRAM than the original model.

SECourses added its own app in `hdi1/App.py`. The Patreon installer sets up the libraries and downloads the models by itself: Fast first, and Dev and Full only when you select them.

## What you get

- 1-click installers for Windows, RunPod and Massed Compute, with RTX 5000 series support.
- Preset sizes or your own width and height.
- Choose the steps, the seed and the number of images, with a gallery for the results.
- The int8 LLaMA option gives better quality and uses more VRAM than the 4-bit one.

## The app

![screencapture-127-0-0-1-7860-2025-04-14-18_41_59](https://github.com/user-attachments/assets/f4ee97e3-8fa8-4e38-bf7b-eba25ffbeac3)

## Files in this repository

- `hdi1/App.py`: the SECourses app. Start it with `python -m hdi1.App`, and add `--share` for a public link.
- `hdi1/web.py`: the simple dashboard of the NF4 project.
- `hdi1/nf4.py`: model loading and image generation.
- `hdi1/models`, `hdi1/pipelines`, `hdi1/schedulers`: the HiDream model code.

## 📖 Guides on furkangozukara.com

- [HiDream NF4 Gradio App: 1-Click Installer for Windows & Cloud](https://furkangozukara.com/apps/hidream-nf4-gradio-app-1-click-installer-for-windows-cloud/): HiDream text-to-image in NF4 quantized form uses less VRAM than the original model; the app downloads Fast first, then Dev and Full only when you use them.
- [Best Local AI Image Model 2026: 6 Tested on Text, Edits and VRAM](https://furkangozukara.com/guides/best-local-ai-image-model/): Six open image models on 11 poster and photo-edit jobs: seconds, peaks, text errors, side-by-side outputs, a pick per GPU from 8 to 32 GB, free ComfyUI steps.
- [AI Image Generation and Editing Apps](https://furkangozukara.com/topics/ai-image/): Text-to-image and image editing apps and guides: Qwen Image, FLUX, HiDream, SANA, Forge, Automatic1111, InstantID, IC-Light, background removal and more.
- [CUDA Out of Memory in ComfyUI: Fixes by Error Text and Stage](https://furkangozukara.com/guides/fix-cuda-out-of-memory-comfyui-swarmui/): CUDA out of memory in ComfyUI or SwarmUI? Match the error and failing node to its fix, see why --lowvram stopped helping, and what lower VRAM cost in 3 tests.

## 🧩 Related SECourses apps and posts

- **[NVIDIA SANA 1-Click Installers & Gradio App: 4K Images on 8 GB VRAM](https://www.patreon.com/posts/116474081)**: NVIDIA Labs SANA text-to-image model in an improved SECourses Gradio app; with all 4 VRAM optimizations, 1K images need 4 GB, 2K 6 GB and 4K 8 GB GPUs. ([guide](https://furkangozukara.com/apps/nvidia-sana-1-click-installers-gradio-app-4k-images-on-8-gb-vram/))
- **[SwarmUI Auto Installer & Ultimate Image and Video Model Downloader](https://www.patreon.com/posts/114517862)**: SwarmUI auto installer with extensions plus a unified AI models downloader for SwarmUI, ComfyUI, Automatic1111 and Forge, with 105 ready SwarmUI presets. ([guide](https://furkangozukara.com/apps/swarmui-auto-installer-ultimate-image-and-video-model-downloader/))
- **[ComfyUI Auto Installer: 1-Click Windows, Linux & Cloud With Presets](https://www.patreon.com/posts/105023709)**: ComfyUI auto installer that sets up Sage Attention, Triton, xFormers and Flash Attention in one click, with ready presets for image, video and lip sync models. ([guide](https://furkangozukara.com/apps/comfyui-auto-installer-1-click-windows-linux-cloud-with-presets/))

## ❓ Questions and answers

**Where is the HiDream 1-click installer?**

It is attached to the [HiDream NF4 app post on Patreon](https://www.patreon.com/posts/126589906).

**What is the difference between HiDream Fast, Dev and Full?**

They are three versions of the same model. The default is 16 steps for Fast, 28 for Dev and 50 for Full, so Fast is the quickest.

**What does "CUDA extension not installed" mean?**

It is a harmless message in the Windows console. The app works normally, and you can ignore it.

**What do I need on Windows?**

Python 3.10, Git, FFmpeg, CUDA, cuDNN and the C++ build tools. The [Windows AI setup video](https://www.youtube.com/watch?v=DrhUHnYfwC0) explains the installation.

## 🔗 SECourses links

[Patreon](https://www.patreon.com/c/SECourses) · [furkangozukara.com](https://furkangozukara.com/) · [YouTube](https://www.youtube.com/@SECourses) · [Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388) · [Stable Diffusion and generative AI hub](https://github.com/FurkanGozukara/Stable-Diffusion) · [About Dr. Furkan Gözükara](https://furkangozukara.com/about/)

<!-- SECOURSES:END -->
