# ComfyUI-MAGI2-PerExpert

[MAGI-2](https://huggingface.co/sand-ai/MAGI-2) (482B parameters, video with sound) in ComfyUI on one card with **8 GB of VRAM**.
It runs [MAGI-2-PerExpert-2.2bit](https://huggingface.co/Avesed/MAGI-2-PerExpert-2.2bit), 164 GB instead of 965 GB,
with its own kernels for NVIDIA cards and the Intel Arc B580.

![Frames of a 10 s clip made on an RTX 3070 with 8 GB](assets/market.jpg)

*10 s, 640 × 384, 25 fps, 16 steps on an RTX 3070 with 8 GB: 33 minutes. Six steps with the LoRA: 15 minutes.*

## What you need

- **Card:** NVIDIA RTX 30, 40 or 50 series with 8 GB (CUDA kernels compile themselves at first use), or an Intel Arc B580. Tested on Linux only; the Intel kernels are built for Linux only
- **RAM:** 32 GB; 20 GB of it get page-locked. More RAM means less reading from disk at every step
- **Disk:** 180 GB. What does not fit in RAM is read again at every step, up to 137 GB, so use an NVMe SSD, best PCIe 4.0

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Avesed/ComfyUI-MAGI2-PerExpert
git clone https://github.com/IHaBiS02/comfyui-fitq   # NVIDIA: opens the small text encoder
pip install auto-round-lib==0.17.0                   # Arc B580: Intel's INT8 attention
cd ../models
hf download Avesed/MAGI-2-PerExpert-2.2bit --local-dir magi2/MAGI-2-PerExpert-2.2bit
```

| File | Goes to |
|---|---|
| Text encoder for NVIDIA: [qwen35_27b_magi2_fitq2_3p5bpw.safetensors](https://huggingface.co/IHaBiS/MAGI-2-FITQ/tree/main/text_encoder), 14 GB. For Arc see below | `models/text_encoders` |
| [wan2.2_vae.safetensors](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/tree/main/split_files/vae) | `models/vae` |
| [ear_vae_44k.pyt](https://huggingface.co/earlab/EAR_VAE/tree/main/pretrained_weight), renamed to `ear_vae_44k.pt` | `models/vae` |
| [6-step LoRA](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main/loras), optional | `models/loras` |

**Text encoder on the Arc B580:** the small file takes 10 minutes per prompt there. The original
[Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) as one file (56 GB) takes 18 seconds once it is loaded, with 64 GB of RAM in use:

```bash
hf download Qwen/Qwen3.5-27B --include "*.safetensors" --local-dir qwen
python -c "from glob import glob; from safetensors.torch import load_file, save_file; save_file({k: v for f in glob('qwen/*.safetensors') for k, v in load_file(f).items()}, 'text_encoders/qwen35_27b.safetensors')"
```

Then open the example workflow from ComfyUI's templates, or `example_workflows/magi2_text_to_video.json`.

## Speed and memory

Seconds per step; the 6-step LoRA needs 6 steps, the plain model 16.

| Clip | RTX 3070, 8 GB | Peak VRAM |
|---|---|---|
| 5 s, 896 × 512, 12.5 fps | 48 | 4.4 GiB |
| 5 s, 896 × 512, 25 fps | 107 | 6.3 GiB |
| 10 s, 640 × 384, 25 fps | 115 | 6.6 GiB |

- With all weights in RAM (170 GB). With 20 GB of RAM for them and an SSD that reads 3.1 GB/s the first clip took 59 s per step.
- CUDA and memory that is not in use at the moment add up to 0.8 GiB: the last clip needs a card without a desktop on it.
- On an Arc B580 with 55 GB of RAM for the weights and an SSD that reads 0.6 GB/s the first clip took 214 s per step.

One layer of the first clip takes 1.05 s on the RTX 3070, 0.79 s on the RTX 5070 and 0.98 s on the Arc B580; there are 40.

## Hints

- **Clips under 5 s get a hum in the sound.** That is the model, not the quantization.
- **Prompts:** describe the picture, the camera and the sound. Long prompts in sections, as in the example workflow, work well.
- **First frame:** put an image of the clip's size through *VAE Encode* (Wan 2.2 VAE) and connect it to `first_frame`.
- `ram_gb` 0 takes all free RAM but 6 GB. Give a number when something else needs the RAM.

## How it works

- Every expert has its own bit width, 1 to 4.5 bits (FITQ 2.0). The kernels decode a slice of an expert to INT8 next to the
  tensor cores and multiply its tokens by it, so the weights are never unpacked in VRAM.
- Attention is INT8 too, with probabilities rounded to 8 bits per query and tile of 64 keys.
- Weights stream from RAM and disk while the card computes with the ones before.
- `python -m tests.test_attention` compares the attention with PyTorch's in fp32 on your card.

## License

The code is under [Apache 2.0](LICENSE), see [NOTICE](NOTICE). The weights are under the
[MAGI Model Community License](https://huggingface.co/Avesed/MAGI-2-PerExpert-2.2bit/blob/main/LICENSE): **non-commercial use only**.
