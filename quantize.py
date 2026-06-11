"""
quantize_model.py

Dynamic quantization (no calibration data needed):
    python quantize_model.py --mode dynamic \
        --input  classifier_full.onnx \
        --output classifier_full_int8.onnx

Static quantization (better accuracy + speed, needs calibration images):
    python quantize_model.py --mode static \
        --input   classifier_full.onnx \
        --output  classifier_full_int8.onnx \
        --cal_dir data/val/face \
        --cal_size 200
"""

import argparse
import os

import cv2
import numpy as np
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantType,
    quantize_dynamic,
    quantize_static,
)


# --------------------------------------------------------------------------- #
#  Preprocessing — must match export_and_infer.py exactly
# --------------------------------------------------------------------------- #

def preprocess(img_bgr: np.ndarray) -> np.ndarray:
    img = img_bgr.astype(np.float32)
    img = (img - 127.5) / 127.5
    img = img[:, :, ::-1]
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, 0)
    return np.ascontiguousarray(img)


# --------------------------------------------------------------------------- #
#  Calibration data reader for static quantization
# --------------------------------------------------------------------------- #

class FaceCalibrationReader(CalibrationDataReader):
    """
    Feeds real images to the quantizer so it can measure activation ranges.
    More images → better calibration → less accuracy loss.
    """

    def __init__(self, img_dir: str, input_name: str, max_images: int = 200):
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        self.paths = [
            os.path.join(img_dir, f) for f in sorted(os.listdir(img_dir))
            if os.path.splitext(f)[1].lower() in exts
        ][:max_images]

        self.input_name = input_name
        self.index = 0

        print(f"[calibration] {len(self.paths)} images from {img_dir}")

    def get_next(self):
        if self.index >= len(self.paths):
            return None

        img = cv2.imread(self.paths[self.index])
        if img is None:
            self.index += 1
            return self.get_next()

        self.index += 1
        return {self.input_name: preprocess(img)}

    def rewind(self):
        self.index = 0


# --------------------------------------------------------------------------- #
#  Opset fix — ORT quantizer needs exactly one domain="" entry
# --------------------------------------------------------------------------- #

def fix_opset_imports(model_path: str) -> str:
    """Deduplicate opset imports. Returns path to fixed model (temp file)."""
    import onnx

    model = onnx.load(model_path)
    domains = [(op.domain, op.version) for op in model.opset_import]

    # Check if fix is needed (duplicates or missing default domain)
    domain_list = [d for d, _ in domains]
    if domain_list.count("") <= 1:
        del model
        return model_path  # no fix needed

    print(f"[quantize] Fixing duplicate opset imports: {domains}")

    # Deduplicate: keep highest version per domain
    seen = {}
    for op in model.opset_import:
        if op.domain not in seen or op.version > seen[op.domain]:
            seen[op.domain] = op.version
    if "" not in seen:
        seen[""] = 17

    del model.opset_import[:]
    for domain, version in seen.items():
        model.opset_import.append(onnx.helper.make_opsetid(domain, version))

    print(f"[quantize] Fixed opset imports:  "
          f"{[(op.domain, op.version) for op in model.opset_import]}")

    fixed_path = model_path.replace(".onnx", "_fixed.onnx")
    onnx.save(model, fixed_path)
    del model
    return fixed_path


# --------------------------------------------------------------------------- #
#  Dynamic quantization
# --------------------------------------------------------------------------- #

def do_dynamic(input_path: str, output_path: str):
    print(f"[quantize] Mode   : dynamic")
    print(f"[quantize] Input  : {input_path}")

    fixed_path = fix_opset_imports(input_path)

    quantize_dynamic(
        model_input=fixed_path,
        model_output=output_path,
        weight_type=QuantType.QUInt8,
    )

    if fixed_path != input_path and os.path.exists(fixed_path):
        os.remove(fixed_path)

    orig_mb = os.path.getsize(input_path) / 1e6
    quant_mb = os.path.getsize(output_path) / 1e6
    print(f"[quantize] Output : {output_path}")
    print(f"[quantize] Size   : {orig_mb:.2f} MB → {quant_mb:.2f} MB "
          f"({quant_mb / orig_mb * 100:.0f}%)")


# --------------------------------------------------------------------------- #
#  Static quantization
# --------------------------------------------------------------------------- #

def do_static(input_path: str, output_path: str, cal_dir: str, cal_size: int):
    import onnx
    from onnxruntime.quantization import CalibrationMethod

    print(f"[quantize] Mode   : static")
    print(f"[quantize] Input  : {input_path}")

    # Determine the model's input name
    model = onnx.load(input_path)
    input_name = model.graph.input[0].name
    del model

    # Pre-process: shape inference + optimization (required by static quant)
    from onnxruntime.quantization import shape_inference

    inferred_path = input_path.replace(".onnx", "_inferred.onnx")
    shape_inference.quant_pre_process(
        input_model_path=input_path,
        output_model_path=inferred_path,
    )

    # Fix duplicate opset imports
    fixed_inferred = fix_opset_imports(inferred_path)
    if fixed_inferred != inferred_path:
        os.replace(fixed_inferred, inferred_path)

    print(f"[quantize] Pre-processed → {inferred_path}")

    reader = FaceCalibrationReader(cal_dir, input_name, max_images=cal_size)

    quantize_static(
        model_input=inferred_path,
        model_output=output_path,
        calibration_data_reader=reader,
        quant_format=ort_quant_format(),
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        calibrate_method=CalibrationMethod.MinMax,
    )

    # Clean up intermediate file
    if os.path.exists(inferred_path):
        os.remove(inferred_path)

    orig_mb = os.path.getsize(input_path) / 1e6
    quant_mb = os.path.getsize(output_path) / 1e6
    print(f"[quantize] Output : {output_path}")
    print(f"[quantize] Size   : {orig_mb:.2f} MB → {quant_mb:.2f} MB "
          f"({quant_mb / orig_mb * 100:.0f}%)")


def ort_quant_format():
    """Return the best quantization format available."""
    try:
        from onnxruntime.quantization import QuantFormat
        return QuantFormat.QDQ  # preferred: QuantizeLinear/DeQuantizeLinear nodes
    except ImportError:
        return None  # fallback to default


# --------------------------------------------------------------------------- #
#  Entry point
# --------------------------------------------------------------------------- #

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode",     required=True, choices=["dynamic", "static"])
    p.add_argument("--input",    required=True, help="classifier_full.onnx")
    p.add_argument("--output",   required=True, help="classifier_full_int8.onnx")
    p.add_argument("--cal_dir",  default=None,  help="calibration image dir (static)")
    p.add_argument("--cal_size", type=int, default=200,
                   help="number of calibration images (static)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.mode == "dynamic":
        do_dynamic(args.input, args.output)

    else:  # static
        assert args.cal_dir, "--cal_dir required for static quantization"
        do_static(args.input, args.output, args.cal_dir, args.cal_size)
