# ComfyUI-MAGI2-PerExpert

[MAGI-2](https://huggingface.co/sand-ai/MAGI-2) (482B parameters, video with sound) in ComfyUI on one card with **8 GB of VRAM**.
It runs [MAGI-2-PerExpert-2.2bit](https://huggingface.co/Avesed/MAGI-2-PerExpert-2.2bit), 164 GB instead of 965 GB,
with its own kernels for NVIDIA cards and the Intel Arc B580.

![Frames of a 10 s clip made on an RTX 3070 with 8 GB](assets/market.jpg)

*10 s, 640 × 384, 25 fps on an RTX 3070 with 8 GB: 15 minutes. A 720p clip with sound, next to the original's: on the
[model's page](https://huggingface.co/Avesed/MAGI-2-PerExpert-2.2bit#sample).*

## What you need

- **Card:** NVIDIA RTX 30, 40 or 50 series with 8 GB (CUDA kernels compile themselves at first use), or an Intel Arc B580 next to a CPU with AVX2. Tested on Linux only; the Intel kernels are built for Linux only
- **RAM:** 32 GB for the 5 s and 10 s clips with 12.5 fps in the table below, 48 GB for the others. 20 GB get page-locked for the weights, up to 13 GB more for a clip that does not fit in VRAM, 21 GB for the 30 s clip on the Arc. More RAM means less reading from disk at every step
- **Disk:** 180 GB. What does not fit in RAM is read again at every step, up to 137 GB, so use an NVMe SSD, best PCIe 4.0

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Avesed/ComfyUI-MAGI2-PerExpert
git clone https://github.com/IHaBiS02/comfyui-fitq   # NVIDIA: opens the small text encoder
cd ../models
hf download Avesed/MAGI-2-PerExpert-2.2bit --local-dir magi2/MAGI-2-PerExpert-2.2bit
```

| File | Goes to |
|---|---|
| Text encoder for NVIDIA: [qwen35_27b_magi2_fitq2_3p5bpw.safetensors](https://huggingface.co/IHaBiS/MAGI-2-FITQ/tree/main/text_encoder), 14 GB. For Arc see below | `models/text_encoders` |
| [wan2.2_vae.safetensors](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/tree/main/split_files/vae) | `models/vae` |
| [ear_vae_44k.pyt](https://huggingface.co/earlab/EAR_VAE/tree/main/pretrained_weight), renamed to `ear_vae_44k.pt` | `models/vae` |

**Text encoder on the Arc B580:** the small file takes 10 minutes per prompt there. The original
[Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) as one file (56 GB) takes 18 seconds once it is loaded, with 64 GB of RAM in use:

```bash
hf download Qwen/Qwen3.5-27B --include "*.safetensors" --local-dir qwen
python -c "from glob import glob; from safetensors.torch import load_file, save_file; save_file({k: v for f in glob('qwen/*.safetensors') for k, v in load_file(f).items()}, 'text_encoders/qwen35_27b.safetensors')"
```

Then open the example workflow from ComfyUI's templates, or `example_workflows/magi2_text_to_video.json`.

## Speed and memory

Whole clips in ComfyUI on an RTX 3070 with 8 GB, from the prompt to the file, 8 steps with `cache`:

| Clip | Time | VRAM while sampling |
|---|---|---|
| 5 s, 896 × 512, 12.5 fps | 8 min | 6.4 GiB |
| 5 s, 896 × 512, 25 fps | 14 min | 4.7 GiB |
| 10 s, 640 × 384, 12.5 fps | 9 min | 6.4 GiB |
| 10 s, 640 × 384, 25 fps | 15 min | 4.8 GiB |
| 5 s, 1280 × 720, 25 fps | 34 min | 6.3 GiB |
| 30 s, 768 × 448, 12.5 fps, `sparse`, sampling alone | 21 min | 6.8 GiB |

- 30 s at 896 × 512 do not fit in 8 GB.
- The text encoder and the VAE are ComfyUI's and take what is free, 7.7 GiB at most here.
- Small clips keep their residual streams on the card, which is why 12.5 fps takes more than 25.
- All weights were in RAM (170 GB; 65 GB of RAM for the 30 s clip). Per step, the first clip takes 42 s that way; with 22 GB of
  RAM for the weights and an SSD that reads 3.1 GB/s it took 6 s more.
- A layer of the first clip takes 1.05 s on the RTX 3070 and 0.24 s on the RTX PRO 6000; there are 40.

Sampling on an Arc B580, with `ram_gb` 45, a PCIe 4.0 SSD and 16 CPU threads:

| Clip | Time | VRAM |
|---|---|---|
| 5 s, 896 × 512, 12.5 fps | 4 min | 6.4 GiB |
| 5 s, 1280 × 720, 25 fps | 23 min | 7.2 GiB |
| 30 s, 896 × 512, 12.5 fps, `sparse` | 20 min | 9.6 GiB |

## Against the original

SGLang's documentation has a [clip of the original BF16 weights](https://docs.sglang.io/cookbook/diffusion/SandAI/MAGI-2)
with its prompt and seed (720p, 25 fps, 5 s, 16 steps). The same request here gives the same woman, framing and words.
Distance to the original's frames, measured on the MP4 files:

| | PSNR | LPIPS |
|---|---|---|
| SGLang, FP8 with cache | 25.6 dB | 0.10 |
| SGLang, 4 bit with cache | 23.1 dB | 0.15 |
| **2.2 bit, 16 steps** (`euler`) | 21.1 dB | 0.22 |
| **2.2 bit, 8 steps with `cache`** (`unipc`, the default) | 20.4 dB | 0.23 |
| **The same with the 3.5-bit text encoder** | 18.5 dB | 0.30 |

## Hints

- **Clips under 5 s get a hum in the sound**, with other quantizations of MAGI-2 too.
- **Prompts:** describe the picture, the camera and the sound. Long prompts in sections, as in the example workflow, work well.
- **First frame:** put an image of the clip's size through *VAE Encode* (Wan 2.2 VAE) and connect it to `first_frame`.
- **`solver`:** `unipc` needs 8 steps, `euler` 16 as the original does, or 6 with the
  [6-step LoRA](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main/loras). The first steps settle what is in the picture:
  with so few of them, things can turn up in it that nobody asked for.
- **`cache`:** the last two of 8 steps compute only the first and last two layers and take over what the others changed before. A
  fifth faster, hardly different. It needs twice the memory for the residual streams: turn it off when RAM is short.
- **`sparse`** computes only the parts of the video that matter to a token in full and the rest from averages, more of it in the first
  three of 8 steps. Made for long clips: people, action and camera stay, things in the background can change.
- `ram_gb` 0 takes all free RAM but 6 GB. Give a number when something else needs the RAM.

## How it works

- Every expert has its own bit width, 1 to 4.5 bits (FITQ 2.0). The kernels decode a slice of an expert to INT8 next to the
  tensor cores and multiply its tokens by it, so the weights are never unpacked in VRAM.
- Attention is INT8 too, with probabilities rounded to 8 bits per query and tile of 64 keys. On the Arc so are the trunk's linear
  layers, which leaves the distance to the original as it is (20.3 dB).
- Weights stream from RAM and disk while the card computes with the ones before. Residual streams (48 KB per
  token) that do not fit on the card stay in RAM too: each piece visits the card while it computes another one. With an Arc the
  CPU mixes them, so only a layer's input and output travel.
- `python -m tests.test_attention` compares the attention with PyTorch's in fp32 on your card, `tests.test_solver` checks the solvers.

## License

The code is under [Apache 2.0](LICENSE), see [NOTICE](NOTICE). The weights are under the
[MAGI Model Community License](https://huggingface.co/Avesed/MAGI-2-PerExpert-2.2bit/blob/main/LICENSE): **non-commercial use only**.
