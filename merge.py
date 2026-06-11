"""
merge_to_single_onnx.py

Merges w600k_mbf.onnx (backbone) and classifier_heads.onnx (heads)
into a single self-contained ONNX file using onnx.compose.
No onnx2torch needed — pure ONNX graph surgery.

Input  : (B, 3, 112, 112) float32 normalised to [-1, 1]
Output : face_logits (B, 2), mask_logits (B, 2)

Usage:
    python merge_to_single_onnx.py \
        --backbone  w600k_mbf.onnx \
        --heads     classifier_heads.onnx \
        --output    classifier_full.onnx \
        --verify \
        --benchmark
"""

import argparse
import os
import time

import numpy as np
import onnx
import onnxruntime as ort


# --------------------------------------------------------------------------- #
#  Merge via onnx.compose
# --------------------------------------------------------------------------- #

def merge(backbone_onnx: str, heads_onnx: str, output_path: str):
    print("=" * 55)
    print("  Merging backbone + heads into single ONNX")
    print("=" * 55)
    print(f"  Backbone : {backbone_onnx}")
    print(f"  Heads    : {heads_onnx}")
    print(f"  Output   : {output_path}")
    print()

    backbone = onnx.load(backbone_onnx)
    heads    = onnx.load(heads_onnx)

    # Upgrade backbone IR version to match heads if needed
    if backbone.ir_version != heads.ir_version:
        print(f"  IR version mismatch: backbone={backbone.ir_version}, heads={heads.ir_version}")
        print(f"  Upgrading backbone IR version to {heads.ir_version}...")
        backbone = onnx.version_converter.convert_version(
            backbone, heads.opset_import[0].version
        )
        backbone.ir_version = heads.ir_version
        print(f"  Done.")

    # The backbone output name and heads input name must be connected
    # Check what they are
    bb_output_name = backbone.graph.output[0].name
    h_input_name   = heads.graph.input[0].name

    print(f"  Backbone output : {bb_output_name}")
    print(f"  Heads input     : {h_input_name}")

    # Merge using onnx.compose.merge_models
    # This connects backbone output → heads input
    from onnx.compose import merge_models

    merged = merge_models(
        backbone, heads,
        io_map=[(bb_output_name, h_input_name)]
    )

    # Clean up output names to be clear
    merged.graph.output[0].name = "face_logits"
    merged.graph.output[1].name = "mask_logits"

    onnx.checker.check_model(merged)
    onnx.save(merged, output_path)

    mb = os.path.getsize(output_path) / 1e6
    print(f"\n  Saved → {output_path}  ({mb:.2f} MB)")
    print(f"\n  Size breakdown:")
    print(f"    Backbone : {os.path.getsize(backbone_onnx)/1e6:.2f} MB")
    print(f"    Heads    : {os.path.getsize(heads_onnx)/1e6:.2f} MB")
    print(f"    Fused    : {mb:.2f} MB")


# --------------------------------------------------------------------------- #
#  Verify
# --------------------------------------------------------------------------- #

def verify(backbone_onnx: str, heads_onnx: str, fused_onnx: str, n: int = 20):
    print("\n" + "=" * 55)
    print("  Verification — chained vs fused outputs")
    print("=" * 55)

    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 3
    providers = ["CPUExecutionProvider"]

    bb_sess     = ort.InferenceSession(backbone_onnx, sess_options=sess_opts, providers=providers)
    heads_sess  = ort.InferenceSession(heads_onnx,    sess_options=sess_opts, providers=providers)
    fused_sess  = ort.InferenceSession(fused_onnx,    sess_options=sess_opts, providers=providers)

    bb_in   = bb_sess.get_inputs()[0].name
    bb_out  = bb_sess.get_outputs()[0].name
    h_in    = heads_sess.get_inputs()[0].name
    f_in    = fused_sess.get_inputs()[0].name

    face_diffs, mask_diffs = [], []

    for _ in range(n):
        x = np.random.uniform(-1, 1, (1, 3, 112, 112)).astype(np.float32)

        # Chained
        emb                    = bb_sess.run([bb_out], {bb_in: x})[0]
        face_chain, mask_chain = heads_sess.run(
            ["face_logits", "mask_logits"], {h_in: emb}
        )

        # Fused
        fused_out = fused_sess.run(None, {f_in: x})
        face_fused, mask_fused = fused_out[0], fused_out[1]

        face_diffs.append(float(np.abs(face_chain - face_fused).max()))
        mask_diffs.append(float(np.abs(mask_chain - mask_fused).max()))

    max_face = max(face_diffs)
    max_mask = max(mask_diffs)

    print(f"  Samples tested      : {n}")
    print(f"  Max face logit diff : {max_face:.8f}")
    print(f"  Max mask logit diff : {max_mask:.8f}")

    if max_face < 1e-4 and max_mask < 1e-4:
        print("\n  Result: PASS ✓ — fused model is numerically identical")
    else:
        print("\n  Result: WARNING — differences detected, check manually")


# --------------------------------------------------------------------------- #
#  Benchmark
# --------------------------------------------------------------------------- #

def benchmark(backbone_onnx: str, heads_onnx: str, fused_onnx: str, runs: int = 200):
    print("\n" + "=" * 55)
    print("  Latency — chained vs fused")
    print("=" * 55)

    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level   = 3
    sess_opts.intra_op_num_threads = os.cpu_count()
    sess_opts.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]

    bb_sess    = ort.InferenceSession(backbone_onnx, sess_options=sess_opts, providers=providers)
    heads_sess = ort.InferenceSession(heads_onnx,    sess_options=sess_opts, providers=providers)
    fused_sess = ort.InferenceSession(fused_onnx,    sess_options=sess_opts, providers=providers)

    bb_in  = bb_sess.get_inputs()[0].name
    bb_out = bb_sess.get_outputs()[0].name
    h_in   = heads_sess.get_inputs()[0].name
    f_in   = fused_sess.get_inputs()[0].name

    inputs = [np.random.uniform(-1, 1, (1, 3, 112, 112)).astype(np.float32)
              for _ in range(runs)]

    # Warm up
    for x in inputs[:10]:
        emb = bb_sess.run([bb_out], {bb_in: x})[0]
        heads_sess.run(["face_logits", "mask_logits"], {h_in: emb})
        fused_sess.run(None, {f_in: x})

    # Chained latency
    chained_lats = []
    for x in inputs:
        t0  = time.perf_counter()
        emb = bb_sess.run([bb_out], {bb_in: x})[0]
        heads_sess.run(["face_logits", "mask_logits"], {h_in: emb})
        chained_lats.append((time.perf_counter() - t0) * 1000)

    # Fused latency
    fused_lats = []
    for x in inputs:
        t0 = time.perf_counter()
        fused_sess.run(None, {f_in: x})
        fused_lats.append((time.perf_counter() - t0) * 1000)

    c = np.array(chained_lats)
    f = np.array(fused_lats)

    print(f"  {'Metric':20s}  {'Chained':>10}  {'Fused':>10}")
    print(f"  {'-'*44}")
    print(f"  {'Mean':20s}  {c.mean():>9.2f}ms  {f.mean():>9.2f}ms")
    print(f"  {'Median':20s}  {np.median(c):>9.2f}ms  {np.median(f):>9.2f}ms")
    print(f"  {'P95':20s}  {np.percentile(c,95):>9.2f}ms  {np.percentile(f,95):>9.2f}ms")
    print(f"  {'P99':20s}  {np.percentile(c,99):>9.2f}ms  {np.percentile(f,99):>9.2f}ms")

    p95 = np.percentile(f, 95)
    print(f"\n  5ms budget (P95): {'PASS ✓' if p95 <= 5.0 else 'FAIL ✗'}")


# --------------------------------------------------------------------------- #
#  Entry point
# --------------------------------------------------------------------------- #

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone",  required=True, help="w600k_mbf.onnx")
    p.add_argument("--heads",     required=True, help="classifier_heads.onnx")
    p.add_argument("--output",    default="classifier_full.onnx")
    p.add_argument("--verify",    action="store_true")
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--runs",      type=int, default=200)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    merge(args.backbone, args.heads, args.output)
    if args.verify:
        verify(args.backbone, args.heads, args.output)
    if args.benchmark:
        benchmark(args.backbone, args.heads, args.output, args.runs)