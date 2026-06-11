"""
onnx_prune.py — Direct ONNX graph-level channel pruning.

No onnx2torch, no torch-pruning. Manipulates the ONNX graph directly,
correctly handling Conv → BN → PReLU chains, depthwise separable convs,
and residual connections.

Usage:
    python onnx_prune.py \
        --input   classifier_full.onnx \
        --output  classifier_full_pruned.onnx \
        --amount  0.3

Then benchmark:
    python export_and_infer.py --mode benchmark \
        --fused_onnx classifier_full_pruned.onnx \
        --img_dir data/val/face --runs 200
"""

import argparse
import os
from collections import defaultdict

import numpy as np
import onnx
from onnx import numpy_helper


# --------------------------------------------------------------------------- #
#  ONNX helpers
# --------------------------------------------------------------------------- #

def load_and_fix(path: str) -> onnx.ModelProto:
    model = onnx.load(path)
    seen = {}
    for op in model.opset_import:
        if op.domain not in seen or op.version > seen[op.domain]:
            seen[op.domain] = op.version
    del model.opset_import[:]
    for domain, version in seen.items():
        model.opset_import.append(onnx.helper.make_opsetid(domain, version))
    return model


def get_initializers(model: onnx.ModelProto) -> dict:
    return {init.name: numpy_helper.to_array(init)
            for init in model.graph.initializer}


def set_initializers(model: onnx.ModelProto, init_dict: dict):
    while len(model.graph.initializer) > 0:
        model.graph.initializer.pop()
    for name, arr in init_dict.items():
        model.graph.initializer.append(numpy_helper.from_array(arr, name=name))


def get_attr(node, name, default=None):
    for attr in node.attribute:
        if attr.name == name:
            if attr.type == onnx.AttributeProto.INT:
                return attr.i
            if attr.type == onnx.AttributeProto.INTS:
                return list(attr.ints)
    return default


def set_attr(node, name, value):
    for attr in node.attribute:
        if attr.name == name:
            attr.i = value
            return


def build_maps(model):
    """Build tensor→consumer and tensor→producer maps."""
    consumers = defaultdict(list)   # tensor_name → [(node, input_idx)]
    producers = {}                  # tensor_name → (node, output_idx)

    for node in model.graph.node:
        for i, inp in enumerate(node.input):
            if inp:
                consumers[inp].append((node, i))
        for i, out in enumerate(node.output):
            if out:
                producers[out] = (node, i)

    return consumers, producers


# --------------------------------------------------------------------------- #
#  Graph analysis
# --------------------------------------------------------------------------- #

def is_depthwise(node, inits):
    if node.op_type != "Conv":
        return False
    groups = get_attr(node, "group", 1)
    if groups <= 1:
        return False
    w = inits.get(node.input[1])
    if w is None:
        return False
    # True depthwise: groups == out_channels AND 1 input channel per group
    return groups == w.shape[0] and w.shape[1] == 1


def is_grouped(node, inits):
    """Grouped conv with >1 input channels per group (not depthwise)."""
    if node.op_type != "Conv":
        return False
    groups = get_attr(node, "group", 1)
    if groups <= 1:
        return False
    w = inits.get(node.input[1])
    if w is None:
        return False
    return groups == w.shape[0] and w.shape[1] > 1


def follow_chain(tensor_name, consumers):
    """
    Follow single-consumer BN/PReLU/Relu chain from a tensor.
    Returns (chain_nodes, final_tensor_name).
    """
    chain = []
    current = tensor_name
    passthrough = {"BatchNormalization", "PRelu", "Relu", "Clip"}

    while True:
        clist = consumers.get(current, [])
        if len(clist) != 1:
            break
        node, _ = clist[0]
        if node.op_type in passthrough:
            chain.append(node)
            current = node.output[0]
        else:
            break

    return chain, current


def find_prunable_groups(model, consumers, inits):
    """
    Identify groups of tensors that can be pruned together.

    A group: Conv→[BN→PReLU]→[DWConv→BN→PReLU]→nextConv
    Skip if the chain feeds into an Add (residual boundary).
    """
    groups = []

    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        if is_depthwise(node, inits):
            continue  # depthwise is part of a preceding group

        # Skip any grouped conv — pruning output channels must be divisible
        # by groups, which constrains pruning too much
        conv_groups = get_attr(node, "group", 1)
        if conv_groups > 1:
            continue

        weight = inits.get(node.input[1])
        if weight is None:
            continue

        out_ch = weight.shape[0]
        if out_ch <= 4:
            continue  # too small to prune

        # Follow chain after this conv
        chain, final_tensor = follow_chain(node.output[0], consumers)

        # Check ALL tensors in the chain for grouped conv consumers
        chain_tensors = [node.output[0]] + [cn.output[0] for cn in chain]
        has_unsafe_consumer = False
        for ct in chain_tensors:
            for consumer_node, _ in consumers.get(ct, []):
                if consumer_node.op_type == "Conv":
                    cg = get_attr(consumer_node, "group", 1)
                    cw = inits.get(consumer_node.input[1])
                    if cg > 1 and cw is not None and cw.shape[1] > 1:
                        has_unsafe_consumer = True
                        break
            if has_unsafe_consumer:
                break
        if has_unsafe_consumer:
            continue  # grouped conv downstream — skip

        # What consumes the final tensor?
        final_consumers = consumers.get(final_tensor, [])
        feeds_add = any(n.op_type == "Add" for n, _ in final_consumers)
        if feeds_add:
            continue  # residual boundary — skip

        # Find next conv
        next_conv = None
        for n, _ in final_consumers:
            if n.op_type == "Conv":
                next_conv = n
                break

        if next_conv is None:
            continue

        # Skip if next conv is a grouped conv (not depthwise) — channel counts
        # must be divisible by groups, making arbitrary pruning unsafe
        if is_grouped(next_conv, inits):
            continue

        group = {
            "conv": node,
            "chain": chain,
            "next_conv": next_conv,
        }

        # If next conv is depthwise, follow through it
        if is_depthwise(next_conv, inits):
            dw_chain, dw_final = follow_chain(next_conv.output[0], consumers)
            group["dw_conv"] = next_conv
            group["dw_chain"] = dw_chain

            # Find pointwise conv after depthwise
            dw_consumers = consumers.get(dw_final, [])
            pw_after_dw = None
            for n, _ in dw_consumers:
                if n.op_type == "Conv":
                    pw_after_dw = n
                    break
            if pw_after_dw:
                group["next_conv"] = pw_after_dw

        # Validate: next conv's input channels must match this conv's output
        final_next = group["next_conv"]
        final_next_w = inits.get(final_next.input[1])
        if final_next_w is not None:
            next_in_ch = final_next_w.shape[1] if get_attr(final_next, "group", 1) == 1 else final_next_w.shape[0]
            if next_in_ch != out_ch:
                continue  # dimension mismatch — skip this group

        groups.append(group)

    return groups


# --------------------------------------------------------------------------- #
#  Pruning logic
# --------------------------------------------------------------------------- #

def compute_importance(weight: np.ndarray) -> np.ndarray:
    """L1 norm per output channel."""
    axes = tuple(i for i in range(weight.ndim) if i != 0)
    return np.sum(np.abs(weight), axis=axes)


def prune_chain_node(node, keep_idx, inits):
    """Prune BN params or PReLU slope."""
    if node.op_type == "BatchNormalization":
        # inputs: X, scale, bias, mean, var
        for idx in [1, 2, 3, 4]:
            if idx < len(node.input) and node.input[idx] in inits:
                inits[node.input[idx]] = inits[node.input[idx]][keep_idx]

    elif node.op_type == "PRelu":
        # inputs: X, slope
        if len(node.input) > 1 and node.input[1] in inits:
            slope = inits[node.input[1]]
            if slope.ndim == 3:      # [C, 1, 1]
                inits[node.input[1]] = slope[keep_idx]
            elif slope.ndim == 1:    # [C]
                inits[node.input[1]] = slope[keep_idx]
            else:
                inits[node.input[1]] = slope[keep_idx]


def prune_group(group: dict, amount: float, inits: dict) -> dict:
    """
    Prune one group of connected tensors.
    Returns info dict with stats and pruning details.
    """
    conv = group["conv"]
    weight_name = conv.input[1]
    weight = inits[weight_name]
    out_ch = weight.shape[0]

    n_keep = max(2, int(round(out_ch * (1 - amount))))
    importance = compute_importance(weight)
    keep_idx = np.sort(np.argsort(importance)[-n_keep:])

    info = {"layer": weight_name, "before": out_ch, "after": n_keep,
            "keep_idx": keep_idx, "pruned_tensors": []}

    # Track all output tensors whose channel count changed
    def record(tensor_name):
        info["pruned_tensors"].append(tensor_name)

    # 1) Conv weight — output channels (dim 0)
    inits[weight_name] = weight[keep_idx]
    record(conv.output[0])

    # 2) Conv bias
    if len(conv.input) > 2 and conv.input[2] and conv.input[2] in inits:
        inits[conv.input[2]] = inits[conv.input[2]][keep_idx]

    # 3) BN / PReLU after conv
    for cn in group["chain"]:
        prune_chain_node(cn, keep_idx, inits)
        record(cn.output[0])

    # 4) Depthwise conv (if present)
    if "dw_conv" in group:
        dw = group["dw_conv"]
        dw_wn = dw.input[1]
        inits[dw_wn] = inits[dw_wn][keep_idx]

        if len(dw.input) > 2 and dw.input[2] and dw.input[2] in inits:
            inits[dw.input[2]] = inits[dw.input[2]][keep_idx]

        set_attr(dw, "group", n_keep)
        record(dw.output[0])

        for cn in group.get("dw_chain", []):
            prune_chain_node(cn, keep_idx, inits)
            record(cn.output[0])

    # 5) Next conv — input channels (dim 1) or depthwise adjustment
    next_conv = group["next_conv"]
    next_wn = next_conv.input[1]
    next_w = inits[next_wn]

    next_groups = get_attr(next_conv, "group", 1)
    if next_groups > 1 and next_groups == next_w.shape[0]:
        # Depthwise — slice dim 0
        if next_w.shape[0] >= out_ch:
            inits[next_wn] = next_w[keep_idx]
            set_attr(next_conv, "group", n_keep)
    else:
        # Regular — slice input channel dim (only if dimensions match)
        if next_w.shape[1] == out_ch:
            inits[next_wn] = next_w[:, keep_idx]

    return info


# --------------------------------------------------------------------------- #
#  Model stats
# --------------------------------------------------------------------------- #

def model_stats(inits: dict, label: str = ""):
    total_params = sum(v.size for v in inits.values())
    total_bytes = sum(v.nbytes for v in inits.values())
    tag = f" ({label})" if label else ""
    print(f"[stats{tag}]")
    print(f"  Parameters : {total_params:,}")
    print(f"  Size       : {total_bytes / 1e6:.2f} MB (weights only)")


def validate_and_fix_convs(model, inits):
    """Check all Conv nodes for consistency. Fix group mismatches."""
    ok = True
    fixes = 0
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        w = inits.get(node.input[1])
        if w is None:
            continue
        groups = get_attr(node, "group", 1)
        out_ch = w.shape[0]
        in_ch_per_group = w.shape[1]

        name = node.name or node.output[0]

        if groups > 1 and out_ch != groups:
            # Depthwise/grouped conv where weight was pruned but groups wasn't updated
            if in_ch_per_group == 1:
                # True depthwise — groups should equal out_ch
                print(f"  [fix] {name}: groups {groups}→{out_ch} (depthwise)")
                set_attr(node, "group", out_ch)
                fixes += 1
            elif out_ch % groups != 0:
                print(f"  [WARN] {name}: out_ch={out_ch} not divisible by groups={groups}")
                ok = False

    if fixes > 0:
        print(f"  [fix] Corrected {fixes} group attributes")
    if ok:
        print(f"[validate] All Conv nodes consistent ✓")
    return ok


def global_fixup(model, inits, pruned_tensor_map):
    """
    After group pruning, fix ALL remaining consumers of pruned tensors.
    pruned_tensor_map: tensor_name → keep_idx
    """
    fixes = 0

    for node in model.graph.node:
        if node.op_type == "Conv":
            feat_input = node.input[0]
            if feat_input not in pruned_tensor_map:
                continue
            keep_idx = pruned_tensor_map[feat_input]
            new_ch = len(keep_idx)
            weight_name = node.input[1]
            w = inits.get(weight_name)
            if w is None:
                continue

            groups = get_attr(node, "group", 1)
            name = node.name or node.output[0]

            if groups > 1:
                expected_in = w.shape[1] * groups
                if expected_in != new_ch and w.shape[0] != new_ch:
                    if w.shape[1] == 1:
                        # True depthwise — safe to fix
                        inits[weight_name] = w[keep_idx]
                        set_attr(node, "group", new_ch)
                        if len(node.input) > 2 and node.input[2] and node.input[2] in inits:
                            inits[node.input[2]] = inits[node.input[2]][keep_idx]
                        pruned_tensor_map[node.output[0]] = keep_idx
                        fixes += 1
                        print(f"  [fixup] {name}: depthwise conv "
                              f"(groups {groups}→{new_ch})")
                    else:
                        # Grouped conv with >1 ch/group — can't fix safely, skip
                        print(f"  [skip] {name}: grouped conv (groups={groups}, "
                              f"ch/group={w.shape[1]}) — cannot fix safely")
                        continue
            else:
                if w.shape[1] != new_ch and w.shape[1] > new_ch:
                    inits[weight_name] = w[:, keep_idx]
                    fixes += 1
                    print(f"  [fixup] {name}: input channels {w.shape[1]}→{new_ch}")

        elif node.op_type == "BatchNormalization":
            feat_input = node.input[0]
            if feat_input not in pruned_tensor_map:
                continue
            keep_idx = pruned_tensor_map[feat_input]
            new_ch = len(keep_idx)
            scale = inits.get(node.input[1])
            if scale is not None and scale.shape[0] != new_ch:
                prune_chain_node(node, keep_idx, inits)
                pruned_tensor_map[node.output[0]] = keep_idx
                fixes += 1
                name = node.name or node.output[0]
                print(f"  [fixup] {name}: BN params {scale.shape[0]}→{new_ch}")
            elif scale is not None:
                pruned_tensor_map[node.output[0]] = keep_idx

        elif node.op_type == "PRelu":
            feat_input = node.input[0]
            if feat_input not in pruned_tensor_map:
                continue
            keep_idx = pruned_tensor_map[feat_input]
            new_ch = len(keep_idx)
            slope = inits.get(node.input[1])
            if slope is not None:
                slope_ch = slope.shape[0]
                if slope_ch != new_ch and slope_ch > new_ch:
                    prune_chain_node(node, keep_idx, inits)
                    fixes += 1
                    name = node.name or node.output[0]
                    print(f"  [fixup] {name}: PReLU slope {slope_ch}→{new_ch}")
            pruned_tensor_map[node.output[0]] = keep_idx

        elif node.op_type in ("Relu", "Clip", "Add"):
            for inp in node.input:
                if inp in pruned_tensor_map:
                    pruned_tensor_map[node.output[0]] = pruned_tensor_map[inp]
                    break

    if fixes > 0:
        print(f"  [fixup] Fixed {fixes} additional consumers")


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #

def prune_onnx(input_path: str, output_path: str, amount: float):
    print(f"[load] {input_path}")
    model = load_and_fix(input_path)
    inits = get_initializers(model)
    consumers, producers = build_maps(model)

    print(f"\n{'='*50}")
    print(f"BEFORE PRUNING")
    print(f"{'='*50}")
    model_stats(inits, "original")

    # Find prunable groups
    groups = find_prunable_groups(model, consumers, inits)
    print(f"\n[prune] Found {len(groups)} prunable groups (amount={amount:.0%})")

    if not groups:
        print("[prune] No prunable groups found — model may have "
              "residual connections on all conv outputs.")
        print("[prune] Saving original model unchanged.")
        onnx.save(model, output_path)
        return

    # Prune each group
    total_pruned = 0
    pruned_tensor_map = {}  # tensor_name → keep_idx
    for i, group in enumerate(groups):
        info = prune_group(group, amount, inits)
        total_pruned += info["before"] - info["after"]
        print(f"  [{i+1:2d}] {info['layer']:40s}  "
              f"{info['before']:4d} → {info['after']:4d} channels")
        # Record all pruned output tensors
        for tname in info["pruned_tensors"]:
            pruned_tensor_map[tname] = info["keep_idx"]

    # Global fixup — propagate channel changes to ALL consumers
    print()
    global_fixup(model, inits, pruned_tensor_map)

    # Write back initializers
    set_initializers(model, inits)

    # Validate and fix conv consistency
    validation_ok = validate_and_fix_convs(model, inits)
    if not validation_ok:
        # Re-write initializers after fixes
        set_initializers(model, inits)

    print(f"\n{'='*50}")
    print(f"AFTER PRUNING")
    print(f"{'='*50}")
    model_stats(inits, "pruned")
    print(f"  Channels removed : {total_pruned}")

    # Clear shape info (stale after pruning) and re-infer
    while len(model.graph.value_info) > 0:
        model.graph.value_info.pop()

    # Save
    onnx.save(model, output_path)
    out_mb = os.path.getsize(output_path) / 1e6
    orig_mb = os.path.getsize(input_path) / 1e6
    print(f"\n[save] {output_path}  ({out_mb:.2f} MB, was {orig_mb:.2f} MB)")

    # Validate
    try:
        onnx.checker.check_model(model)
        print(f"[check] ONNX model valid ✓")
    except Exception as e:
        print(f"[check] Validation warning: {e}")
        print(f"[check] Model may still work — try benchmarking")


# --------------------------------------------------------------------------- #
#  Entry point
# --------------------------------------------------------------------------- #

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input",  required=True, help="classifier_full.onnx")
    p.add_argument("--output", required=True, help="classifier_full_pruned.onnx")
    p.add_argument("--amount", type=float, default=0.3,
                   help="fraction of channels to prune (default 0.3)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    assert 0.0 < args.amount < 1.0

    prune_onnx(args.input, args.output, args.amount)

    print(f"\n[next] Benchmark:")
    print(f"  python export_and_infer.py --mode benchmark "
          f"--fused_onnx {args.output} --img_dir data/val/face --runs 200")