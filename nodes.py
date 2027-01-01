"""ComfyUI nodes: MAGI-2 with a bit width per expert, on NVIDIA cards and the Arc B580."""
import os

import comfy.latent_formats
import comfy.model_management as mm
import comfy.utils
import folder_paths
import torch
from comfy_api.latest import ComfyExtension, io

from .magi2 import audio as sound
from .magi2.model import Magi2, latent_lengths
from .magi2.solver import SOLVERS

folder_paths.add_model_folder_path("magi2", os.path.join(folder_paths.models_dir, "magi2"))
Model = io.Custom("MAGI2_MODEL")
KEEP_FREE = 6e9  # bytes of RAM left to everything else when ram_gb is 0
# The start of the original's prompt; other words change the features.
RULES = ("以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
         "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
         "请结合参考素材理解后面的 User Prompt。\n\n")


def models():
    return {name: os.path.join(root, name) for root in folder_paths.get_folder_paths("magi2") if os.path.isdir(root)
            for name in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, name, "experts"))}


def free_ram():
    free = mm.get_free_memory(torch.device("cpu")) - KEEP_FREE
    return min(free, mm.MAX_PINNED_MEMORY) if mm.MAX_PINNED_MEMORY > 0 else free


class Loader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MAGI2Loader", display_name="MAGI-2 Loader", category="MAGI-2",
            description="Opens a model folder in models/magi2. The weights are read while the clip is made.",
            inputs=[io.Combo.Input("model", options=list(models())),
                    io.Combo.Input("lora", options=["none", *folder_paths.get_filename_list("loras")], tooltip="The 6-step LoRA, for example."),
                    io.Int.Input("ram_gb", default=0, min=0, max=2048, tooltip="RAM for the weights; what does not fit is read from disk "
                                 "at every step. 0: all that is free but 6 GB.")],
            outputs=[Model.Output()])

    @classmethod
    def execute(cls, model, lora, ram_gb):
        lora = None if lora == "none" else folder_paths.get_full_path_or_raise("loras", lora)
        return io.NodeOutput((Magi2(models()[model], lora), ram_gb * 1e9))


class Prompt(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MAGI2Prompt", display_name="MAGI-2 Prompt", category="MAGI-2",
            description="Text features of Qwen3.5-27B as MAGI-2 expects them.",
            inputs=[io.Clip.Input("clip"), io.String.Input("text", multiline=True, dynamic_prompts=True)],
            outputs=[io.Conditioning.Output()])

    @classmethod
    def execute(cls, clip, text):
        parts = [clip.tokenize(t, skip_template=True) for t in (f"<|im_start|>user\n{RULES}User Prompt:", "\n", text, "<|im_end|>\n")]
        name = next(iter(parts[0]))
        words = [p[name][0] for p in parts]
        clip = clip.clone()
        clip.clip_layer(-3)
        features = clip.encode_from_tokens({name: [sum(words, [])]})
        return io.NodeOutput([[features[:, len(words[0]) + len(words[1]):], {}]])


class Sampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MAGI2Sampler", display_name="MAGI-2 Sampler", category="MAGI-2",
            description="Makes the picture and sound latents of a clip.",
            inputs=[Model.Input("model"), io.Conditioning.Input("prompt"),
                    io.Int.Input("width", default=896, min=256, max=1920, step=16), io.Int.Input("height", default=512, min=256, max=1920, step=16),
                    io.Float.Input("seconds", default=5.0, min=1.0, max=30.0, step=0.5, tooltip="Clips under 5 s get a hum in the sound."),
                    io.Combo.Input("fps", options=["12.5", "25"], tooltip="25 takes more than twice as long as 12.5."),
                    io.Combo.Input("solver", options=list(SOLVERS), tooltip="unipc: 8 steps. euler: 16 steps as the original, or 6 with the 6-step LoRA."),
                    io.Int.Input("steps", default=8, min=1, max=100),
                    io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                    io.Boolean.Input("cache", default=True, tooltip="The last quarter of unipc's steps skip the experts: a fifth faster, hardly "
                                     "different. euler: six of 16 steps, a third faster, slightly different."),
                    io.Boolean.Input("sparse", default=False, optional=True, tooltip="Approximates the attention to parts of the video that matter little. "
                                     "Pays off in long or large clips; the background can change."),
                    io.Latent.Input("first_frame", optional=True, tooltip="An image of the clip's size through VAE Encode (Wan 2.2 VAE).")],
            outputs=[io.Latent.Output(display_name="video"), io.Latent.Output(display_name="audio"), io.Float.Output(display_name="fps")])

    @classmethod
    def execute(cls, model, prompt, width, height, seconds, fps, solver, steps, seed, cache, sparse=False, first_frame=None):
        (magi2, ram), fps = model, float(fps)
        frames, audio = latent_lengths(seconds, fps)
        space = comfy.latent_formats.Wan22()
        if first_frame is not None:
            first_frame = space.process_in(first_frame["samples"])[0, :, :1]
            if first_frame.shape[2:] != (height // 16, width // 16):
                raise ValueError(f"first_frame has to be {width} x {height}")
        mm.unload_all_models()
        bar = comfy.utils.ProgressBar(1)

        def progress(done, total):
            mm.throw_exception_if_processing_interrupted()
            bar.update_absolute(done, total)

        try:
            video, audio = magi2.sample(prompt[0][0][0], (frames, height // 16, width // 16), audio, fps, steps, seed,
                                        ram or free_ram(), first_frame, solver, cache, sparse, progress)
        finally:
            mm.soft_empty_cache()
        return io.NodeOutput({"samples": space.process_out(video[None])}, {"samples": audio.T[None]}, fps)


class AudioDecode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MAGI2AudioDecode", display_name="MAGI-2 Audio Decode", category="MAGI-2",
            inputs=[io.Latent.Input("audio"), io.Combo.Input("vae", options=folder_paths.get_filename_list("vae"), tooltip="ear_vae_44k.pt")],
            outputs=[io.Audio.Output()])

    @classmethod
    def execute(cls, audio, vae):
        device = mm.get_torch_device()
        decoder = sound.load(folder_paths.get_full_path_or_raise("vae", vae)).to(device)
        wave = decoder(audio["samples"].to(device, torch.float32).transpose(1, 2))
        return io.NodeOutput({"waveform": wave.clamp(-1, 1).cpu(), "sample_rate": sound.RATE})


class Extension(ComfyExtension):
    async def get_node_list(self):
        return [Loader, Prompt, Sampler, AudioDecode]


async def comfy_entrypoint():
    return Extension()
