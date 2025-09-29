#!/usr/bin/env python3
# shift_ufm_from_imgzip_multi.py (overall progress, spawn-safe, optional backward, temp files beside img.zip)
import argparse
import io
import os
import re
import sys
import threading
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from uuid import uuid4

# ---- UFM imports ----
from uniflowmatch.models.ufm import (
    UniFlowMatchClassificationRefinement,
    UniFlowMatchConfidence,
)

# ---------- helpers ----------
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

def load_pil_from_zip(zf: ZipFile, name: str) -> Image.Image:
    with zf.open(name, "r") as f:
        return Image.open(io.BytesIO(f.read())).convert("RGB")

def pad_batch_to_multiple_of_8(batch_tensors):
    sizes = [(t.shape[-2], t.shape[-1]) for t in batch_tensors]
    max_h = max(h for h, _ in sizes)
    max_w = max(w for _, w in sizes)
    pad_h = (8 - (max_h % 8)) % 8
    pad_w = (8 - (max_w % 8)) % 8
    Hpad, Wpad = max_h + pad_h, max_w + pad_w
    padded = []
    for t, (h, w) in zip(batch_tensors, sizes):
        dh, dw = Hpad - h, Wpad - w
        if dh or dw:
            t = F.pad(t, (0, dw, 0, dh))
        padded.append(t)
    batch = torch.cat(padded, dim=0)
    return batch, sizes

def split_evenly(items, n):
    n = max(1, n)
    k, m = divmod(len(items), n)
    chunks, start = [], 0
    for i in range(n):
        end = start + k + (1 if i < m else 0)
        chunks.append(items[start:end])
        start = end
    return chunks

def build_pairs(img_zip_path: Path, allowed_scenes=None):
    with ZipFile(img_zip_path, "r") as zin:
        names = [n for n in zin.namelist() if n.lower().endswith(IMG_EXTS)]
    scenes = {}
    for n in names:
        if "/" not in n:
            continue
        scene, _ = n.split("/", 1)
        if allowed_scenes and scene not in allowed_scenes:
            continue
        scenes.setdefault(scene, []).append(n)
    for s in scenes:
        scenes[s].sort(key=natural_key)

    pairs = []
    for scene, files in scenes.items():
        for i in range(len(files) - 1):
            prev_name = files[i]
            next_name = files[i + 1]
            out_rel_fwd = f"{os.path.splitext(prev_name)[0]}.npz"   # i -> i+1 under prev
            out_rel_bwd = f"{os.path.splitext(next_name)[0]}.npz"  # i+1 -> i under next
            pairs.append((prev_name, next_name, out_rel_fwd, out_rel_bwd))
    return pairs, scenes

def write_npz_to_zip(zout: ZipFile, relpath: str, array_hw2: np.ndarray):
    bio = io.BytesIO()
    flow_compressed = array_hw2.astype(np.float16, copy=False)
    np.savez_compressed(bio, flow=flow_compressed)
    zout.writestr(relpath, bio.getvalue())

def write_mask_to_zip(zout: ZipFile, relpath: str, mask_hw: np.ndarray):
    """
    Save boolean covisibility mask (HxW) as npz with key 'mask' (dtype=bool).
    """
    bio = io.BytesIO()
    mask_bool = (mask_hw > 0.5) if mask_hw.dtype != np.bool_ else mask_hw
    np.savez_compressed(bio, mask=mask_bool.astype(np.bool_))
    zout.writestr(relpath, bio.getvalue())

# ---------- worker ----------
def worker_process(rank: int,
                   device_id: int | None,
                   img_zip_str: str,
                   tmp_zip_fwd_str: str,
                   tmp_zip_bwd_str: str | None,
                   tmp_zip_cov_fwd_str: str | None,
                   tmp_zip_cov_bwd_str: str | None,
                   pairs_chunk: list[tuple[str, str, str, str]],
                   weights_kind: str,
                   use_half: bool,
                   batch_size: int,
                   progress_queue):
    # Initialize CUDA only here (child, spawn-safe)
    device = torch.device(f"cuda:{device_id}" if (device_id is not None and torch.cuda.is_available()) else "cpu")

    # Map old --weights to UFM variants: large -> Refine (more accurate), small -> Base (faster)
    if weights_kind == "large":
        model = UniFlowMatchClassificationRefinement.from_pretrained("infinity1096/UFM-Refine")
    else:
        model = UniFlowMatchConfidence.from_pretrained("/app/share06_data/UFM-Base")
    model = model.to(device).eval()

    amp = (use_half and device.type == "cuda")

    zin = ZipFile(img_zip_str, "r")
    zout_fwd = ZipFile(tmp_zip_fwd_str, "w", compression=ZIP_DEFLATED, compresslevel=6)
    zout_fwd.writestr("_meta.txt", "generated_by=shift_ufm_from_imgzip_multi.py\nformat=npz(flow: float32 HxWx2)\n")
    zout_bwd = None
    if tmp_zip_bwd_str is not None:
        zout_bwd = ZipFile(tmp_zip_bwd_str, "w", compression=ZIP_DEFLATED, compresslevel=6)
        zout_bwd.writestr("_meta.txt", "generated_by=shift_ufm_from_imgzip_multi.py\nformat=npz(flow: float32 HxWx2)\n")

    zout_cov_fwd = None
    if tmp_zip_cov_fwd_str is not None:
        zout_cov_fwd = ZipFile(tmp_zip_cov_fwd_str, "w", compression=ZIP_DEFLATED, compresslevel=6)
        zout_cov_fwd.writestr("_meta.txt", "generated_by=shift_ufm_from_imgzip_multi.py\nformat=npz(mask: bool HxW)\n")

    zout_cov_bwd = None
    if tmp_zip_cov_bwd_str is not None:
        zout_cov_bwd = ZipFile(tmp_zip_cov_bwd_str, "w", compression=ZIP_DEFLATED, compresslevel=6)
        zout_cov_bwd.writestr("_meta.txt", "generated_by=shift_ufm_from_imgzip_multi.py\nformat=npz(mask: bool HxW)\n")

    try:
        bs = max(1, batch_size)
        for start in range(0, len(pairs_chunk), bs):
            chunk = pairs_chunk[start:start+bs]

            prev_imgs = [load_pil_from_zip(zin, p[0]) for p in chunk]
            next_imgs = [load_pil_from_zip(zin, p[1]) for p in chunk]
            # keep original preprocessing -> CHW float in [0,1] on device
            t_prev_list = [to_tensor(im).unsqueeze(0).to(device) for im in prev_imgs]
            t_next_list = [to_tensor(im).unsqueeze(0).to(device) for im in next_imgs]

            t_prev_b, sizes_prev = pad_batch_to_multiple_of_8(t_prev_list)  # [B,3,H,W]
            t_next_b, sizes_next = pad_batch_to_multiple_of_8(t_next_list)  # [B,3,H,W]

            # Convert to HWC uint8 batches for UFM (stays on same device)
            src_hwc = (t_prev_b * 255.0).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()
            tgt_hwc = (t_next_b * 255.0).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()

            with torch.no_grad():
                # forward (i -> i+1)
                if amp and device.type == "cuda":
                    with torch.cuda.amp.autocast(dtype=torch.float16):
                        result_fwd = model.predict_correspondences_batched(
                            source_image=src_hwc, target_image=tgt_hwc
                        )
                else:
                    result_fwd = model.predict_correspondences_batched(
                        source_image=src_hwc, target_image=tgt_hwc
                    )

                # flows: [B,2,H,W], cov: [B,H,W] (float or bool)
                flow_fwd_b = result_fwd.flow.flow_output  # tensor
                cov_fwd_b = result_fwd.covisibility.mask  # tensor

                for j, (_, _, out_rel_fwd, _) in enumerate(chunk):
                    H1, W1 = sizes_prev[j]
                    flow = flow_fwd_b[j, :, :H1, :W1].permute(1, 2, 0).contiguous().float().cpu().numpy()  # HxWx2
                    write_npz_to_zip(zout_fwd, out_rel_fwd, flow)

                    if zout_cov_fwd is not None:
                        cov = cov_fwd_b[j, :H1, :W1].contiguous().float().cpu().numpy()  # HxW
                        write_mask_to_zip(zout_cov_fwd, out_rel_fwd, cov)

                del result_fwd, flow_fwd_b, cov_fwd_b
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                # backward (i+1 -> i)
                if zout_bwd is not None or zout_cov_bwd is not None:
                    if amp and device.type == "cuda":
                        with torch.cuda.amp.autocast(dtype=torch.float16):
                            result_bwd = model.predict_correspondences_batched(
                                source_image=tgt_hwc, target_image=src_hwc
                            )
                    else:
                        result_bwd = model.predict_correspondences_batched(
                            source_image=tgt_hwc, target_image=src_hwc
                        )

                    flow_bwd_b = result_bwd.flow.flow_output
                    cov_bwd_b = result_bwd.covisibility.mask

                    for j, (_, _, _, out_rel_bwd) in enumerate(chunk):
                        H2, W2 = sizes_next[j]
                        if zout_bwd is not None:
                            flow = flow_bwd_b[j, :, :H2, :W2].permute(1, 2, 0).contiguous().float().cpu().numpy()
                            write_npz_to_zip(zout_bwd, out_rel_bwd, flow)
                        if zout_cov_bwd is not None:
                            cov = cov_bwd_b[j, :H2, :W2].contiguous().float().cpu().numpy()
                            write_mask_to_zip(zout_cov_bwd, out_rel_bwd, cov)

                    del result_bwd, flow_bwd_b, cov_bwd_b
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

            # report progress (pairs processed)
            try:
                progress_queue.put(len(chunk))
            except Exception:
                pass

    finally:
        zout_fwd.close()
        if zout_bwd is not None:
            zout_bwd.close()
        if zout_cov_fwd is not None:
            zout_cov_fwd.close()
        if zout_cov_bwd is not None:
            zout_cov_bwd.close()
        zin.close()
        # signal done
        try:
            progress_queue.put("__done__")
        except Exception:
            pass

# ---------- merge ----------
def merge_zips(final_zip: Path, tmp_zip_paths: list[Path], header_text: str):
    with ZipFile(final_zip, "w", compression=ZIP_DEFLATED, compresslevel=6) as outz:
        outz.writestr("_meta.txt", header_text)
        seen = {"_meta.txt"}
        for tmp in tmp_zip_paths:
            with ZipFile(tmp, "r") as z:
                for n in z.namelist():
                    if n in seen:
                        continue
                    outz.writestr(n, z.read(n))
                    seen.add(n)

# ---------- progress listener (runs in a thread) ----------
def progress_listener(q, total_pairs, n_workers):
    done = 0
    bar = tqdm(total=total_pairs, desc="Total pairs", position=0)
    try:
        while done < n_workers:
            item = q.get()
            if item == "__done__":
                done += 1
            else:
                try:
                    bar.update(int(item))
                except Exception:
                    pass
    finally:
        bar.close()

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser("SHIFT: multi-GPU batched UFM (forward + optional backward) from img.zip")
    ap.add_argument("--img-zip", required=True, type=Path, help="Path to input img.zip")
    ap.add_argument("--out-zip", type=Path, default=None,
                    help="Path to final forward flow.zip (default: sibling of img.zip)")
    ap.add_argument("--out-zip-bwd", type=Path, default=None,
                    help="Optional: final backward flow zip; if set, compute (i+1 -> i)")
    # keep original flag name, map to UFM variants: large=Refine, small=Base
    ap.add_argument("--weights", choices=["large", "small"], default="small",
                    help="Model size: large=UFM-Refine (accurate), small=UFM-Base (faster)")
    ap.add_argument("--half", action="store_true", help="Use AMP on GPU (float16 compute)")
    ap.add_argument("--batch-size", type=int, default=1, help="Pairs per GPU per step (default: 1)")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite final zip(s) if exist")
    ap.add_argument("--devices", type=str, default=None,
                    help="Comma-separated CUDA device indices, e.g. '0,1,3'. Default: all visible GPUs. "
                         "If no CUDA available, runs on CPU (single process).")
    ap.add_argument("--scenes", type=str, default=None,
                    help="Optional comma-separated list of scene prefixes to process (e.g. '0001,0002')")
    # NEW: covisibility outputs
    ap.add_argument("--out-zip-cov", type=Path, default=None,
                    help="Optional: final forward covisibility zip (boolean masks).")
    ap.add_argument("--out-zip-cov-bwd", type=Path, default=None,
                    help="Optional: final backward covisibility zip (boolean masks).")
    args = ap.parse_args()

    if args.batch_size < 1:
        print("ERROR: --batch-size must be >= 1", file=sys.stderr); sys.exit(1)
    if not args.img_zip.is_file():
        print(f"ERROR: Not a file: {args.img_zip}", file=sys.stderr); sys.exit(1)

    out_zip_fwd = args.out_zip or args.img_zip.with_name("flow.zip")
    out_zip_bwd = args.out_zip_bwd
    out_zip_cov_fwd = args.out_zip_cov
    out_zip_cov_bwd = args.out_zip_cov_bwd

    # collisions
    for pth in [out_zip_fwd, out_zip_bwd, out_zip_cov_fwd, out_zip_cov_bwd]:
        if pth and pth.exists() and not args.overwrite:
            print(f"ERROR: Output zip exists: {pth} (use --overwrite)", file=sys.stderr); sys.exit(1)

    # devices
    if torch.cuda.is_available():
        if args.devices:
            dev_ids = [int(x) for x in args.devices.split(",") if x.strip() != ""]
        else:
            dev_ids = list(range(torch.cuda.device_count()))
    else:
        dev_ids = [None]  # CPU fallback single worker

    # scenes
    allowed_scenes = None
    if args.scenes:
        allowed_scenes = set(s.strip() for s in args.scenes.split(",") if s.strip())

    # pairs
    pairs, scenes_map = build_pairs(args.img_zip, allowed_scenes)
    total_pairs = len(pairs)
    print(f"Found {len(scenes_map)} scene(s), {sum(len(v) for v in scenes_map.values())} frames, {total_pairs} pairs.")
    if total_pairs == 0:
        print("Nothing to do."); sys.exit(0)

    # split
    num_workers = max(1, len(dev_ids))
    chunks = split_evenly(pairs, num_workers)

    # ---- temp files beside img.zip ----
    tmp_dir = args.img_zip.parent.resolve()
    run_tag = f"{args.img_zip.stem}_{uuid4().hex[:8]}"  # unique per run
    print(f"Temp files in: {tmp_dir}  (tag: {run_tag})")

    tmp_fwd_paths = []
    tmp_bwd_paths = [] if out_zip_bwd else None
    tmp_cov_fwd_paths = [] if out_zip_cov_fwd else None
    tmp_cov_bwd_paths = [] if out_zip_cov_bwd else None

    for i in range(num_workers):
        tmp_fwd_paths.append(tmp_dir / f".{run_tag}.flow.rank{i}.zip")
        if out_zip_bwd:
            if tmp_bwd_paths is None:
                tmp_bwd_paths = []
            tmp_bwd_paths.append(tmp_dir / f".{run_tag}.flow_back.rank{i}.zip")
        if out_zip_cov_fwd:
            if tmp_cov_fwd_paths is None:
                tmp_cov_fwd_paths = []
            tmp_cov_fwd_paths.append(tmp_dir / f".{run_tag}.cov.rank{i}.zip")
        if out_zip_cov_bwd:
            if tmp_cov_bwd_paths is None:
                tmp_cov_bwd_paths = []
            tmp_cov_bwd_paths.append(tmp_dir / f".{run_tag}.cov_back.rank{i}.zip")

    ctx = mp.get_context("spawn")
    manager = mp.Manager()                 # manager process
    progress_q = manager.Queue()           # picklable proxy queue

    listener = threading.Thread(
        target=progress_listener,
        args=(progress_q, total_pairs, sum(1 for c in chunks if len(c) > 0)),
        daemon=True
    )
    listener.start()

    # spawn workers
    with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as ex:
        futures = []
        for i, dev_id in enumerate(dev_ids):
            if len(chunks[i]) == 0:
                continue
            futures.append(ex.submit(
                worker_process,
                i, dev_id,
                str(args.img_zip),
                str(tmp_fwd_paths[i]),
                str(tmp_bwd_paths[i]) if out_zip_bwd else None,
                str(tmp_cov_fwd_paths[i]) if out_zip_cov_fwd else None,
                str(tmp_cov_bwd_paths[i]) if out_zip_cov_bwd else None,
                chunks[i],
                args.weights,
                args.half,
                args.batch_size,
                progress_q,
            ))
        for f in as_completed(futures):
            f.result()

    listener.join()
    manager.shutdown()

    # merge finals
    print("Merging forward flow zips ...")
    merge_zips(out_zip_fwd, tmp_fwd_paths,
               "generated_by=shift_ufm_from_imgzip_multi.py\nformat=npz(flow: float32 HxWx2)\n")
    if out_zip_bwd:
        print("Merging backward flow zips ...")
        merge_zips(out_zip_bwd, tmp_bwd_paths,
                   "generated_by=shift_ufm_from_imgzip_multi.py\nformat=npz(flow: float32 HxWx2)\n")

    if out_zip_cov_fwd:
        print("Merging forward covisibility zips ...")
        merge_zips(out_zip_cov_fwd, tmp_cov_fwd_paths,
                   "generated_by=shift_ufm_from_imgzip_multi.py\nformat=npz(mask: bool HxW)\n")
    if out_zip_cov_bwd:
        print("Merging backward covisibility zips ...")
        merge_zips(out_zip_cov_bwd, tmp_cov_bwd_paths,
                   "generated_by=shift_ufm_from_imgzip_multi.py\nformat=npz(mask: bool HxW)\n")

    # cleanup temp files (keep directory)
    for p in tmp_fwd_paths:
        try:
            os.remove(p)
        except Exception:
            pass
    if tmp_bwd_paths:
        for p in tmp_bwd_paths:
            try:
                os.remove(p)
            except Exception:
                pass
    if tmp_cov_fwd_paths:
        for p in tmp_cov_fwd_paths:
            try:
                os.remove(p)
            except Exception:
                pass
    if tmp_cov_bwd_paths:
        for p in tmp_cov_bwd_paths:
            try:
                os.remove(p)
            except Exception:
                pass

    print(f"Done.\nForward flows -> {out_zip_fwd.resolve()}")
    if out_zip_bwd:
        print(f"Backward flows -> {out_zip_bwd.resolve()}")
    if out_zip_cov_fwd:
        print(f"Forward covisibility -> {out_zip_cov_fwd.resolve()}")
    if out_zip_cov_bwd:
        print(f"Backward covisibility -> {out_zip_cov_bwd.resolve()}")

if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()
