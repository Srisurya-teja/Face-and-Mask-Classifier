"""
model.py

Uses the pretrained MobileFaceNet ONNX (from InsightFace / your existing
buffalo_s or buffalo_l pack) as a frozen feature extractor.

The ONNX model outputs a 512-d embedding from a 112x112 face crop —
exactly what your landmark model already produces.

Two lightweight PyTorch heads sit on top:
  - face_head : Face (1) vs Non-Face (0)
  - mask_head : Mask (1) vs No-Mask (0)

Only the heads are trained. The backbone never needs retraining.
"""

import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort


class MobileFaceNetONNX:
 
    def __init__(self, onnx_path: str):
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in ort.get_available_providers()
            else ["CPUExecutionProvider"]
        )
        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 3   

        self.sess = ort.InferenceSession(onnx_path, sess_options=sess_options,
                                         providers=providers)
        self.input_name  = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name
        print(f"[backbone] Loaded {onnx_path}")
        print(f"[backbone] Provider : {self.sess.get_providers()[0]}")
        print(f"[backbone] Input    : {self.sess.get_inputs()[0].shape}")
        print(f"[backbone] Output   : {self.sess.get_outputs()[0].shape}")

    def get_embeddings(self, images_np: np.ndarray) -> np.ndarray:
        """
        images_np : (B, 3, 112, 112) float32, normalised to [-1, 1]
        returns   : (B, 512) float32
        """
        return self.sess.run([self.output_name], {self.input_name: images_np})[0]


class DualHeadClassifier(nn.Module):
    """
    Two independent classification heads that operate on the 512-d
    MobileFaceNet embedding.

    face_head : 0 = non-face,  1 = face
    mask_head : 0 = no-mask,   1 = mask
    """

    def __init__(self, embedding_dim: int = 512):
        super().__init__()

        self.face_head = nn.Sequential(
            nn.Linear(embedding_dim, 128),
            nn.PReLU(128),
            nn.Dropout(0.3),
            nn.Linear(128, 2),
        )

        self.mask_head = nn.Sequential(
            nn.Linear(embedding_dim, 128),
            nn.PReLU(128),
            nn.Dropout(0.3),
            nn.Linear(128, 2),
        )

    def forward(self, embeddings: torch.Tensor):
        """
        embeddings : (B, 512) — output of MobileFaceNetONNX.get_embeddings()
                     already moved to the correct device
        returns    : face_logits (B, 2),  mask_logits (B, 2)
        """
        return self.face_head(embeddings), self.mask_head(embeddings)