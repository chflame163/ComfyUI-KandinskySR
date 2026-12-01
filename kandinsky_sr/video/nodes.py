"""Kandinsky 6.0 VSR 2.0 nodes: load the DiT, the KVAE and the latent upscalers; upscale an image batch x2, x2.25 or x4.

Images in, images out: no fps is handled anywhere. Every input frame is kept (the reference's thinning of sources
above 24 fps is dropped) and the model simply treats the sequence as its training rate; timing is the caller's
business, downstream (Save Video / Video Combine), where the fps is set."""
import logging
import os
import time

import numpy as np
import torch

import comfy.model_management
import comfy.utils
import folder_paths
from comfy_api.latest import io

from . import kvae as kvae_module
from . import latent_upscaler as lu_module
from . import pipeline
from .loader import load_dit
from .video_io import ArrayFrames

log = logging.getLogger("KandinskySR")
SCALES = {"2x": 2.0, "2.25x": 2.25, "4x": 4.0}


def _files(folder, prefix):
    return [f for f in folder_paths.get_filename_list(folder) if os.path.basename(f).startswith(prefix)]


def _other_gpus():
    """CUDA devices other than ComfyUI's, as "cuda:N (name)"."""
    if not torch.cuda.is_available():
        return []
    main = comfy.model_management.get_torch_device()
    return [f"cuda:{i} ({torch.cuda.get_device_name(i)})" for i in range(torch.cuda.device_count())
            if torch.device("cuda", i) != main]


def _default(files, preferred):
    return next((f for f in files if f.endswith(preferred)), files[0] if files else None)


class VideoSRModels:
    """The model set: a DiT and a KVAE per card (pipeline.Card), the latent upscalers on the main card, each loaded
    on the first run at its scale."""

    def __init__(self, cards, upscaler_paths):
        self.cards, self.upscaler_paths, self.upscalers = cards, upscaler_paths, {}

    def upscaler(self, scale):
        if scale not in self.upscalers:
            self.upscalers[scale] = lu_module.load_latent_upscaler(self.upscaler_paths[scale])
        return self.upscalers[scale]


class LoadKandinskyVideoSRModels(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        dits = _files("diffusion_models", "kandinsky6_vsr")
        vaes = _files("vae", "kandinsky_kvae")
        x2 = _files("latent_upscale_models", "kandinsky6_sr_latent_upscaler_x2")
        x4 = _files("latent_upscale_models", "kandinsky6_sr_latent_upscaler_x4")
        return io.Schema(
            node_id="KandinskyVideoSRLoader",
            display_name="Load Kandinsky Video SR Models",
            category="Kandinsky SR",
            description="Loads Kandinsky 6.0 Video Super-Resolution 2.0: the SR DiT, the KVAE video autoencoder and the x2 "
                        "and x4 latent upscalers (each read when a run first needs it).",
            inputs=[
                io.Combo.Input("dit", options=dits, default=_default(dits, "_bf16.safetensors"),
                               tooltip="models/diffusion_models: kandinsky6_vsr_2.0_distilled2steps_bf16 (tools/convert_vsr_dit.py)."),
                io.Combo.Input("kvae", options=vaes, default=_default(vaes, "_bf16.safetensors"),
                               tooltip="models/vae: kandinsky_kvae_3d_2.0_t4s16 (tools/convert_kvae.py)."),
                io.Combo.Input("upscaler_x2", options=x2, default=_default(x2, "_bf16.safetensors"),
                               tooltip="models/latent_upscale_models: the x2 latent upscaler, used by the 2x and 2.25x routes."),
                io.Combo.Input("upscaler_x4", options=x4, default=_default(x4, "_bf16.safetensors"),
                               tooltip="models/latent_upscale_models: the x4 latent upscaler, used by the 4x route."),
                io.Combo.Input("second_gpu", options=["none"] + _other_gpus(), default="none", advanced=True, optional=True,
                               tooltip="Run tiles on a second card too: it gets its own copy of the DiT and the KVAE (about "
                                       "6.5 GB more RAM) and takes the next tile whenever it is free, so a faster card does "
                                       "more of them. Each card computes in its own arithmetic: a tile from another card model "
                                       "differs at the bf16 noise level."),
            ],
            outputs=[io.Custom("KANDINSKY_VIDEO_SR").Output(display_name="models")],
        )

    @classmethod
    def execute(cls, dit, kvae, upscaler_x2, upscaler_x4, second_gpu="none") -> io.NodeOutput:
        path = lambda folder, name: folder_paths.get_full_path_or_raise(folder, name)  # noqa: E731
        devices = [None] + ([torch.device(second_gpu.split(" ")[0])] if second_gpu != "none" else [])
        cards = [pipeline.Card(load_dit(path("diffusion_models", dit), device=device),
                               kvae_module.load_kvae(path("vae", kvae), device=device)) for device in devices]
        return io.NodeOutput(VideoSRModels(cards, {2: path("latent_upscale_models", upscaler_x2),
                                                    4: path("latent_upscale_models", upscaler_x4)}))


class KandinskyVideoSRUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KandinskyVideoSRUpscale",
            display_name="Kandinsky Video SR Upscale",
            category="Kandinsky SR",
            description="Tiled video super-resolution: the batch is encoded once, each tile is upscaled in latent space, "
                        "refined by the DiT in two steps and decoded, and the tiles are blended into the output, returned "
                        "as an image batch. Every input frame is kept: no resampling, no fps, the model treats the sequence "
                        "as 24 fps (its training rate). Batches longer than window_frames (361) run in overlapping windows, "
                        "cross-faded where they meet.",
            inputs=[
                io.Custom("KANDINSKY_VIDEO_SR").Input("models"),
                io.Image.Input("images", tooltip="The frames to upscale, in order; all of them are kept, one output frame "
                                                 "per input frame. Set the playback rate downstream, at the Save Video node."),
                io.Combo.Input("scale", options=list(SCALES), default="2x",
                               tooltip="Output size = input x scale. 2.25x is a 1.125x bilinear pre-upscale followed by 2x."),
                io.Int.Input("seed", default=42, min=0, max=0xffffffffffffffff, control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="Seed of the start noise; tile i uses seed + i (the reference's default is 42)."),
                io.Float.Input("overlap", default=0.2, min=0.0, max=0.9, step=0.05, advanced=True,
                               tooltip="Least overlap between neighbouring tiles, as a fraction of the tile; the grid takes the "
                                       "fewest tiles that keep it. More overlap: more tiles, smoother seams."),
                io.Combo.Input("kernels", options=["fast", "exact"], default="fast", optional=True,
                               tooltip="fast: the DiT's attention with float16 P V, its norms in fused kernels and the KVAE "
                                       "decode in float16 (CUDA with Triton): at the reference's own bf16 noise, faster. "
                                       "exact: the reference's arithmetic. Without Triton the DiT runs plain-torch NABLA."),
                io.Int.Input("window_frames", default=361, min=25, max=505, step=8, advanced=True, optional=True,
                             tooltip="Longest piece of the batch the model sees at once (1 + 8k frames; it was trained on 121 "
                                     "and holds up to 361). A longer batch runs in windows of this many frames that share 9 "
                                     "frames, cross-faded where they meet; detail softens briefly at each join. 17 would make "
                                     "the windows hop less than they overlap and double-write the joins, hence the floor of 25."),
                io.Combo.Input("stitch", options=["pixels", "latent"], default="pixels", optional=True,
                               tooltip="pixels: decode every tile and blend the frames, as the reference does. latent: blend "
                                       "the tiles' latents and decode the whole frame once: about 2x faster to decode, a "
                                       "little sharper where tiles overlap (kernels fast on a CUDA card)."),
            ],
            outputs=[io.Image.Output(tooltip="The upscaled frames: [B, H, W, 3] float in [0, 1], exactly one per input "
                                             "frame, in order.")],
        )

    @classmethod
    def execute(cls, models, images, scale, seed, overlap=0.2, kernels="fast", stitch="pixels",
                window_frames=361) -> io.NodeOutput:
        source = ArrayFrames(images, 24.0)  # the fps is metadata only: nothing resamples or re-times the batch
        started = time.perf_counter()
        device = models.cards[0].device
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        try:
            return cls.run(models, source, scale, seed, overlap, kernels, stitch, window_frames, device, started)
        finally:
            source.close()

    @classmethod
    def run(cls, models, source, scale, seed, overlap, kernels, stitch, window_frames, device, started):
        """The batch a temporal window at a time: each window runs the whole pipeline, and the frames two windows
        share are cross-faded linearly. Nothing is resampled: every input frame is kept and lands in the output
        batch at its own index; the model treats the sequence as 24 fps, its training rate."""
        total = source.total
        first = source.get(0, 1)
        if not len(first):
            raise ValueError("Kandinsky Video SR Upscale: the input has no frames")
        buffer, buffer_start = [first[0]], 0  # the source frames of the current window, from clip frame buffer_start

        def read_until(stop):
            """Source frames up to clip frame `stop`."""
            while buffer_start + len(buffer) < min(stop, total):
                got = source.get(buffer_start + len(buffer), buffer_start + len(buffer) + 1)
                if not len(got):
                    break
                buffer.append(got[0])

        # the first window and one frame past it before planning, so the windows come from the frames the batch holds
        read_until(window_frames + 1)
        starts, padded = pipeline.window_starts(total, window_frames)
        span = window_frames if len(starts) > 1 else padded
        plan = pipeline.Plan(span, first.shape[1], first.shape[2], SCALES[scale], overlap)
        out_h, out_w = plan.out_size
        log.info("Kandinsky VSR: %d frames %dx%d -> %dx%d (%s), %d window(s) of %d frames, %d tiles of %dx%d, "
                 "seed %d, kernels %s, stitch %s", total, first.shape[2], first.shape[1], out_w, out_h, scale,
                 len(starts), span, len(plan.tiles), plan.tile[1], plan.tile[0], seed, kernels, stitch)

        def window_video(start):
            nonlocal buffer, buffer_start
            buffer, buffer_start = buffer[start - buffer_start:], start
            read_until(start + span + 1)  # one frame past the window, so a short batch ends the loop before another window
            frames = buffer[:span] + buffer[-1:] * (span - len(buffer))  # past the batch's end: copies of its last frame
            return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()

        upscaler = models.upscaler(plan.tiling)
        steps = len(starts) * len(plan.tiles) * (models.cards[0].dit.sampler["nfe"] + 1)
        progress = comfy.utils.ProgressBar(steps)
        timings, written = {}, [0]
        frames_out = torch.full((total, out_h, out_w, 3), float("nan"), dtype=torch.float32)  # the batch, filled as windows finish

        with comfy.model_management.cuda_device_context(device):
            def put(frames):  # uint8 [n, out_h, out_w, 3] on the device: the frames still within the batch
                take = min(frames.shape[0], total - written[0])
                if take > 0:
                    frames_out[written[0]:written[0] + take] = frames[:take].cpu().float().div_(255)
                    written[0] += take

            held, prev_end = None, None  # the previous window's last frames, not written yet, and its end
            for k, start in enumerate(starts):
                if start >= total:
                    break
                video_u8 = window_video(start)
                last = k == len(starts) - 1 or starts[k + 1] >= total or total <= start + span
                fade = prev_end - pipeline.WINDOW_OVERLAP if held is not None else start
                keep_from = start + span if last else start + span - pipeline.WINDOW_OVERLAP
                new_held, position = [], [start]

                def emit(chunk, fade=fade, keep_from=keep_from, held=held, new_held=new_held, position=position):
                    f0 = position[0]
                    position[0] += chunk.shape[0]
                    for a, b, part in ((None, fade, "skip"), (fade, prev_end if held is not None else fade, "blend"),
                                       (prev_end if held is not None else fade, keep_from, "write"), (keep_from, None, "hold")):
                        lo = max(f0, a) if a is not None else f0
                        hi = min(f0 + chunk.shape[0], b) if b is not None else f0 + chunk.shape[0]
                        if hi <= lo or part == "skip":
                            continue
                        frames = chunk[lo - f0:hi - f0]
                        if part == "blend":
                            weight = (torch.arange(lo - fade, hi - fade, device=frames.device) + 1).view(-1, 1, 1, 1) / (pipeline.WINDOW_OVERLAP + 1)
                            frames = (held[lo - fade:hi - fade].float() * (1 - weight) + frames.float() * weight).round_().to(torch.uint8)
                        if part == "hold":
                            new_held.append(frames.clone())
                        else:
                            put(frames)

                part = pipeline.upscale(models.cards, upscaler, video_u8, plan, seed, emit, kernels=kernels,
                                        stitch_mode=stitch, first_frame=None if len(starts) == 1 else start // 4,
                                        progress=progress)
                for key, value in part.items():
                    if isinstance(value, float):
                        timings[key] = timings.get(key, 0.0) + value
                    elif isinstance(value, tuple):
                        timings[key] = tuple(round(a + b, 2) for a, b in zip(timings.get(key, (0, 0)), value))
                    else:
                        timings[key] = value
                held, prev_end = (torch.cat(new_held) if new_held else None), start + span
                if len(starts) > 1:
                    log.info("Kandinsky VSR: window %d/%d (frames %d-%d) done at %.1f s, peak VRAM %.1f GB", k + 1,
                             len(starts), start, min(start + span, total) - 1, time.perf_counter() - started,
                             torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0)
                if last:
                    break
        elapsed = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        log.info("Kandinsky VSR: %d frames in %.1f s (%s), peak VRAM %.1f GB", written[0], elapsed,
                 ", ".join(f"{k} {v:.1f} s" if isinstance(v, float) else f"{k} {v}" for k, v in timings.items()), peak)
        return io.NodeOutput(frames_out)


NODES = [LoadKandinskyVideoSRModels, KandinskyVideoSRUpscale]
