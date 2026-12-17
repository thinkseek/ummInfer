#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline weight converter for FireRedTeam/FireRedASR2-LLM -> pure C++/CUDA native format.

Merges LoRA (r=64, lora_alpha=16 -> scale=0.25) into Qwen2-7B-Instruct base weights,
quantizes the 28-layer LLM linear weights + lm_head to per-row symmetric biased-UINT8
(W8A16: w_u8 = clamp(round(w / scale), -127, 127) + 128, scale = max(|w|) / 127.0),
extracts 80-dim Kaldi CMVN mean/inv_std from cmvn.ark, and exports clean safetensors
bundles consumed directly by native/firered_asr2/ with zero Python at inference time.
"""

import argparse
import json
import math
import os
import shutil
import struct
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def read_kaldi_cmvn_ark(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse Kaldi binary matrix (BDM / BFM) cmvn.ark without external kaldiio."""
    raw = path.read_bytes()
    pos = 0
    if raw[pos : pos + 2] == b"\x00B":
        pos += 2
    tag = raw[pos : pos + 2]
    pos += 2
    if raw[pos : pos + 1] == b" ":
        pos += 1
    if tag == b"DM":
        dtype = np.float64
        elem = 8
    elif tag == b"FM":
        dtype = np.float32
        elem = 4
    else:
        raise ValueError(f"Unsupported Kaldi matrix tag: {tag!r}")
    assert raw[pos] == 4, f"Expected int32 row header, got {raw[pos]}"
    rows = struct.unpack_from("<i", raw, pos + 1)[0]
    pos += 5
    assert raw[pos] == 4, f"Expected int32 col header, got {raw[pos]}"
    cols = struct.unpack_from("<i", raw, pos + 1)[0]
    pos += 5
    mat = np.frombuffer(raw, dtype=dtype, count=rows * cols, offset=pos).reshape(rows, cols)
    assert rows == 2 and cols >= 2, f"Unexpected CMVN shape: {mat.shape}"
    dim = cols - 1
    count = float(mat[0, dim])
    assert count >= 1.0, f"Invalid CMVN count: {count}"
    means = np.zeros(dim, dtype=np.float32)
    inv_std = np.zeros(dim, dtype=np.float32)
    for d in range(dim):
        m = float(mat[0, d]) / count
        v = (float(mat[1, d]) / count) - m * m
        if v < 1e-20:
            v = 1e-20
        means[d] = m
        inv_std[d] = 1.0 / math.sqrt(v)
    return means, inv_std


def quantize_rowwise_u8(w_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 biased by +128 (exact W8A16 kernel convention)."""
    w = w_f32.float()
    amax = w.abs().amax(dim=-1)
    scale = torch.clamp(amax / 127.0, min=1e-12)
    q = torch.round(w / scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int16) + 128
    return q.to(torch.uint8).contiguous(), scale.to(torch.float32).contiguous()


def load_qwen2_shards(qwen_dir: Path) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    shard_files = sorted(qwen_dir.glob("model-*.safetensors"))
    if not shard_files:
        single = qwen_dir / "model.safetensors"
        if single.exists():
            shard_files = [single]
    assert shard_files, f"No safetensors shards found in {qwen_dir}"
    for sf in shard_files:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
    return tensors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("/data01/models/FireRedASR2-LLM"))
    ap.add_argument("--dst", type=Path, default=Path("/data01/models/FireRedASR2-LLM-native"))
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.dst.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Parsing CMVN from {args.src / 'cmvn.ark'} ...")
    means, inv_std = read_kaldi_cmvn_ark(args.src / "cmvn.ark")
    print(f"      CMVN dim={len(means)}, mean[0]={means[0]:.4f}, inv_std[0]={inv_std[0]:.4f}")

    print(f"[2/4] Loading {args.src / 'model.pth.tar'} ...")
    ckpt = torch.load(args.src / "model.pth.tar", map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    ckpt_args = vars(ckpt["args"]) if hasattr(ckpt["args"], "__dict__") else dict(ckpt["args"])

    # Separate encoder/adapter tensors vs LLM LoRA tensors.
    enc_tensors: dict[str, torch.Tensor] = {
        "cmvn.mean": torch.from_numpy(means),
        "cmvn.inv_std": torch.from_numpy(inv_std),
    }
    lora_pairs: dict[str, dict[str, torch.Tensor]] = {}
    n_enc_layers = 0
    for k, v in sd.items():
        if k.startswith("encoder.") or k.startswith("encoder_projector."):
            if k.startswith("encoder.layer_stack."):
                idx = int(k.split(".")[2])
                n_enc_layers = max(n_enc_layers, idx + 1)
            # Keep small 1D norms/biases/pe/conv2d/dwconv in FP32, large 2D linears in BF16.
            if (
                v.ndim == 2
                and v.numel() >= 65536
                and not k.endswith("pos_bias_u")
                and not k.endswith("pos_bias_v")
            ):
                enc_tensors[k] = v.to(torch.bfloat16).contiguous()
            elif k.endswith("pointwise_conv1.weight") or k.endswith("pointwise_conv2.weight"):
                enc_tensors[k] = v.squeeze(-1).to(torch.bfloat16).contiguous()
            elif k.endswith("depthwise_conv.weight"):
                enc_tensors[k] = v.squeeze(1).to(torch.float32).contiguous()
            else:
                enc_tensors[k] = v.to(torch.float32).contiguous()
        elif k.startswith("llm.base_model.model."):
            rest = k[len("llm.base_model.model.") :]
            if ".lora_A.default.weight" in rest:
                base_k = rest.replace(".lora_A.default.weight", ".weight")
                lora_pairs.setdefault(base_k, {})["A"] = v.float()
            elif ".lora_B.default.weight" in rest:
                base_k = rest.replace(".lora_B.default.weight", ".weight")
                lora_pairs.setdefault(base_k, {})["B"] = v.float()

    enc_out = args.dst / "firered_asr2_encoder.safetensors"
    save_file(enc_tensors, str(enc_out))
    print(
        f"      Saved {len(enc_tensors)} encoder/adapter tensors ({n_enc_layers} Conformer layers) "
        f"-> {enc_out} ({enc_out.stat().st_size / 1e6:.1f} MB)"
    )

    print(f"[3/4] Loading Qwen2-7B-Instruct shards, merging {len(lora_pairs)} LoRA adapters (scale={args.lora_alpha / args.lora_r}) ...")
    qwen_dir = args.src / "Qwen2-7B-Instruct"
    qwen_cfg = json.loads((qwen_dir / "config.json").read_text())
    qwen_sd = load_qwen2_shards(qwen_dir)
    lora_scale = args.lora_alpha / float(args.lora_r)

    llm_tensors: dict[str, torch.Tensor] = {}
    merged_count = 0
    for k, v in qwen_sd.items():
        is_linear = (
            (k.startswith("model.layers.") and k.endswith("_proj.weight"))
            or k == "lm_head.weight"
        )
        if k in lora_pairs:
            pair = lora_pairs[k]
            delta = (pair["B"] @ pair["A"]) * lora_scale
            w_merged = v.float() + delta
            merged_count += 1
        else:
            w_merged = v

        if is_linear:
            w_u8, w_scale = quantize_rowwise_u8(w_merged)
            llm_tensors[k + ".u8"] = w_u8
            llm_tensors[k + ".scale"] = w_scale
        elif k == "model.embed_tokens.weight":
            llm_tensors[k] = w_merged.to(torch.bfloat16).contiguous()
        else:
            llm_tensors[k] = w_merged.to(torch.float32).contiguous()

    assert merged_count == len(lora_pairs), f"Merged {merged_count}/{len(lora_pairs)} LoRA adapters"
    llm_out = args.dst / "firered_asr2_llm_w8.safetensors"
    save_file(llm_tensors, str(llm_out))
    print(
        f"      Merged {merged_count} LoRA adapters & saved {len(llm_tensors)} W8A16 LLM tensors "
        f"-> {llm_out} ({llm_out.stat().st_size / 1e9:.2f} GB)"
    )

    print("[4/4] Writing manifest.json & copying tokenizer assets ...")
    for fname in ("vocab.json", "merges.txt", "tokenizer.json", "tokenizer_config.json"):
        src_f = qwen_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, args.dst / fname)

    manifest = {
        "format": "firered_asr2_llm_native_v1",
        "source_model": "FireRedTeam/FireRedASR2-LLM",
        "encoder_file": "firered_asr2_encoder.safetensors",
        "llm_file": "firered_asr2_llm_w8.safetensors",
        "sample_rate": 16000,
        "fbank": {
            "num_mel_bins": 80,
            "frame_length_ms": 25.0,
            "frame_shift_ms": 10.0,
            "preemphasis": 0.97,
            "low_freq": 20.0,
            "high_freq": 8000.0,
            "snip_edges": True,
            "remove_dc_offset": True,
            "window": "povey",
        },
        "encoder": {
            "idim": 80,
            "d_model": 1280,
            "n_layers": n_enc_layers,
            "n_heads": 20,
            "d_head": 64,
            "ffn_dim": 5120,
            "conv_kernel_size": 33,
            "subsampling_context": 7,
            "adapter_downsample_rate": int(ckpt_args.get("encoder_downsample_rate", 2)),
        },
        "llm": {
            "hidden_size": int(qwen_cfg["hidden_size"]),
            "intermediate_size": int(qwen_cfg["intermediate_size"]),
            "num_hidden_layers": int(qwen_cfg["num_hidden_layers"]),
            "num_attention_heads": int(qwen_cfg["num_attention_heads"]),
            "num_key_value_heads": int(qwen_cfg["num_key_value_heads"]),
            "head_dim": int(qwen_cfg["hidden_size"] // qwen_cfg["num_attention_heads"]),
            "vocab_size": int(qwen_cfg["vocab_size"]),
            "rms_norm_eps": float(qwen_cfg["rms_norm_eps"]),
            "rope_theta": float(qwen_cfg["rope_theta"]),
            "quant": "rowwise_u8_bias128",
            "lora_merged": {"r": args.lora_r, "alpha": args.lora_alpha},
            "prompt_prefix_ids": [151644, 872, 198],
            "prompt_suffix_ids": [14880, 46670, 61443, 111268, 17714, 87335, 151645, 198, 151644, 77091, 198],
            "eos_token_ids": [151645, 151643],
        },
    }
    (args.dst / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"DONE in {time.perf_counter() - t0:.1f}s -> {args.dst}")


if __name__ == "__main__":
    main()
