"""Original EEGViT-Base with a fixed STFT replacing its temporal convolution.

All 195 pretrained encoder/CLS/final-norm tensors are retained exactly. The
frequency projection, BatchNorm, original depthwise channel patch projection,
149-position table, and original-style two-logit classifier start fresh.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re

import torch
from torch import Tensor, nn
from transformers import ViTConfig, ViTForImageClassification
from transformers.models.vit.modeling_vit import ViTPatchEmbeddings

CHECKPOINT_ID = "google/vit-base-patch16-224"
CHECKPOINT_REVISION = "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3"
CHECKPOINT_SHA256 = "1cea07110a4a47edc51420b2dda6f3b8b58e7256e8f44b4ea6aa9696162ccb5d"
CONFIG_SHA256 = "abdf73cc4ce79495a83f32a8c9265daa7a1363f5a3efa4704c88a6e7f45ad19d"
PRETRAINED_TENSOR_COUNT = 195
PRETRAINED_PARAMETER_COUNT = 85_056_768
PARAMETER_COUNT = 85_972_410


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def state_sha256(state):
    digest = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous()
        header = json.dumps([key, list(tensor.shape), str(tensor.dtype)]).encode()
        digest.update(len(header).to_bytes(8, "little"))
        digest.update(header)
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def is_pretrained_key(name):
    return (name.startswith("vit.encoder.") or name.startswith("vit.layers.")
            or name.startswith("vit.layernorm.") or name == "vit.embeddings.cls_token")


def canonical_key(name):
    """Map Transformers 5 names back to the pinned Transformers 4 checkpoint."""
    name = re.sub(r"^vit\.layers\.", "vit.encoder.layer.", name)
    for old, new in ((".attention.q_proj.", ".attention.attention.query."),
                     (".attention.k_proj.", ".attention.attention.key."),
                     (".attention.v_proj.", ".attention.attention.value."),
                     (".attention.o_proj.", ".attention.output.dense."),
                     (".mlp.fc1.", ".intermediate.dense."),
                     (".mlp.fc2.", ".output.dense.")):
        name = name.replace(old, new)
    return name


def pretrained_layout(model):
    selected = {name: tensor for name, tensor in model.state_dict().items()
                if is_pretrained_key(name)}
    layer_ids = {int(match.group(1)) for name in selected
                 if (match := re.match(r"^vit\.(?:encoder\.layer|layers)\.(\d+)\.", name))}
    count = sum(tensor.numel() for tensor in selected.values())
    if len(selected) != PRETRAINED_TENSOR_COUNT or count != PRETRAINED_PARAMETER_COUNT \
            or layer_ids != set(range(12)):
        raise RuntimeError("Incomplete 195-tensor / 85,056,768-parameter pretrained encoder")
    return selected


def encoder_hashes(model):
    result = {canonical_key(name): tensor_hash(value)
              for name, value in pretrained_layout(model).items()}
    if len(result) != PRETRAINED_TENSOR_COUNT:
        raise RuntimeError("Pretrained tensor name mapping is not one-to-one")
    return result


class EEGSTFT(nn.Module):
    """Fixed 1-s Hann STFT, 0.25-s hop; preserve all 0..100 Hz bins.

    Power = |STFT|^2 / sum(window^2), with interior one-sided bins doubled.
    The representation is log1p(power). This is a scaled power spectrum, not a
    PSD per Hz; it has no per-window, per-patient, or fitted normalization.
    Inputs retain the benchmark's microvolt/100 units. FFT always uses float32.
    """
    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(200), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or tuple(x.shape[1:]) != (16, 2000):
            raise ValueError(f"Expected [B,16,2000], got {tuple(x.shape)}")
        if not x.is_floating_point():
            raise ValueError("EEG inputs must be floating-point benchmark values")
        with torch.autocast(device_type=x.device.type, enabled=False):
            window = self.window.to(device=x.device, dtype=torch.float32)
            z = torch.stft(x.float().reshape(-1, 2000), n_fft=200,
                           hop_length=50, win_length=200, window=window,
                           center=False, normalized=False, onesided=True,
                           return_complex=True)
            power = z.abs().square() / window.square().sum()
            scale = torch.ones(101, device=x.device, dtype=torch.float32)
            scale[1:-1] = 2
            power = power * scale[None, :, None]
            return power.log1p().reshape(x.shape[0], 16, 101, 37)


class Model(nn.Module):
    def __init__(self, checkpoint_path=None, seed=3407, pretrained=True,
                 checkpoint_revision=CHECKPOINT_REVISION):
        super().__init__()
        self.seed = int(seed)
        self.spectrogram = EEGSTFT()
        source_hash = config_hash = None
        proof = {"source_tensors_loaded": 0, "retained_tensors": 0,
                 "retained_parameters": 0, "retained_exact": False}
        if pretrained:
            if checkpoint_path is None:
                raise ValueError("A local pinned model.safetensors is required")
            if checkpoint_revision != CHECKPOINT_REVISION:
                raise ValueError("Checkpoint revision does not match pinned Google ViT weights")
            checkpoint_path = Path(checkpoint_path).expanduser().absolute()
            if checkpoint_path.name != "model.safetensors":
                raise ValueError("Expected the pinned model.safetensors file")
            config_path = checkpoint_path.parent / "config.json"
            source_hash, config_hash = file_sha256(checkpoint_path), file_sha256(config_path)
            if source_hash != CHECKPOINT_SHA256 or config_hash != CONFIG_SHA256:
                raise ValueError("Checkpoint/config SHA-256 does not match pinned Google ViT assets")
        elif checkpoint_path is not None:
            raise ValueError("Use checkpoint_path=None for architecture-only checkpoint restoration")

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.conv1 = nn.Conv2d(101, 256, 1, bias=False)
            self.batchnorm1 = nn.BatchNorm2d(256)
            if pretrained:
                vit, loading_info = ViTForImageClassification.from_pretrained(
                    str(checkpoint_path.parent), local_files_only=True,
                    use_safetensors=True, output_loading_info=True,
                    attn_implementation="sdpa")
                failures = {key: loading_info.get(key) for key in
                            ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
                            if loading_info.get(key)}
                if failures:
                    raise RuntimeError(f"ImageNet checkpoint did not load exactly: {failures}")
                from safetensors import safe_open
                with safe_open(str(checkpoint_path), framework="pt", device="cpu") as source:
                    source_keys = list(source.keys())
                    source_retained = {name: tensor_hash(source.get_tensor(name))
                                       for name in source_keys if is_pretrained_key(name)}
                    excluded = {name: list(source.get_slice(name).get_shape()) for name in source_keys
                                if not is_pretrained_key(name)}
                before = encoder_hashes(vit)
                if len(source_keys) != 200 or before != source_retained:
                    raise RuntimeError("Loaded encoder differs from the pinned source tensors")
            else:
                config = ViTConfig(hidden_size=768, num_hidden_layers=12,
                                   num_attention_heads=12, intermediate_size=3072,
                                   hidden_act="gelu", hidden_dropout_prob=0.0,
                                   attention_probs_dropout_prob=0.0, layer_norm_eps=1e-12,
                                   initializer_range=0.02, qkv_bias=True, num_labels=1000)
                config._attn_implementation = "sdpa"
                vit = ViTForImageClassification(config)
            config = vit.config
            for key, expected in {"hidden_size": 768, "num_hidden_layers": 12,
                                  "num_attention_heads": 12, "intermediate_size": 3072}.items():
                if getattr(config, key) != expected:
                    raise ValueError(f"EEGViT-Base requires {key}={expected}")
            config.num_channels, config.image_size, config.patch_size = 256, (16, 37), (4, 1)
            embedding = ViTPatchEmbeddings(config)
            embedding.projection = nn.Conv2d(256, 768, (4, 1), stride=(4, 1), groups=256)
            if embedding.num_patches != 148:
                raise RuntimeError("Unexpected EEGViT STFT token count")
            vit.vit.embeddings.patch_embeddings = embedding
            vit.vit.embeddings.image_size = embedding.image_size
            vit.vit.embeddings.patch_size = embedding.patch_size
            positions = nn.Parameter(torch.empty(1, 149, 768))
            nn.init.trunc_normal_(positions, mean=0.0, std=config.initializer_range)
            vit.vit.embeddings.position_embeddings = positions
            vit.classifier = nn.Sequential(nn.Linear(768, 1000), nn.Dropout(0.1), nn.Linear(1000, 2))
            self.vit = vit
            pretrained_layout(vit)
            if pretrained:
                after = encoder_hashes(vit)
                if before != after:
                    raise RuntimeError("STFT input adaptation modified pretrained encoder tensors")
                proof = {"source_tensors_loaded": 200, "source_missing_keys": [],
                         "source_unexpected_keys": [], "retained_tensors": len(after),
                         "retained_parameters": PRETRAINED_PARAMETER_COUNT,
                         "retained_exact": True, "source_tensor_sha256": source_retained,
                         "retained_actual_tensor_sha256": after,
                         "replaced_source_tensors": excluded,
                         "verification": "Pinned file/config hashes; all 195 source tensor hashes match before and after adaptation"}
        if sum(p.numel() for p in self.parameters()) != PARAMETER_COUNT:
            raise RuntimeError("Unexpected EEGViT-Base + STFT parameter count")
        self._initial_metadata = {
            "architecture": "EEGViT-Base-STFT", "seed": self.seed,
            "source_sha256": file_sha256(__file__),
            "checkpoint": {"id": CHECKPOINT_ID, "revision": CHECKPOINT_REVISION if pretrained else None,
                           "path": str(checkpoint_path) if checkpoint_path is not None else None,
                           "weights_sha256": source_hash, "config_sha256": config_hash},
            "pretrained_verified": bool(pretrained and proof["retained_exact"]),
            "pretrained_load": proof, "initial_state_sha256": state_sha256(self.state_dict()),
            "input": {"shape": [16, 2000], "sampling_rate": 200, "seconds": 10,
                      "units": "microvolts/100"},
            "stft": {"n_fft": 200, "win_length": 200, "hop_length": 50, "center": False,
                     "window": "periodic Hann", "frequency_hz": [0, 100], "shape": [16, 101, 37],
                     "power": "abs(STFT)^2 / sum(window^2); double interior one-sided bins",
                     "transform": "log1p(power)", "fitted_normalization": False, "fft_dtype": "float32"},
            "cnn": {"spectrogram_permutation": "B,C,F,T -> B,F,C,T",
                    "frequency_projection": "Conv2d(101,256,1,bias=False)",
                    "normalization": "Original BatchNorm2d(256)",
                    "patch_projection": "Original Conv2d(256,768,(4,1),stride=(4,1),groups=256)",
                    "grid": [4, 37], "tokens": 148, "new_activation": None},
            "transformer": {"hidden_size": 768, "layers": 12, "heads": 12, "intermediate_size": 3072,
                            "total_tokens": 149, "position_encoding": "New learned 149x768 table",
                            "attention_implementation": "sdpa"},
            "classifier": {"pooling": "final normalized CLS at token index 0", "layers": [768, 1000, 2],
                           "dropout": 0.1, "activation_between_linear_layers": None, "MIL": False},
            "new_parameters": ["conv1", "batchnorm1", "depthwise_patch_projection", "position_embeddings", "classifier"],
            "versions": {"torch": torch.__version__, "transformers": importlib.metadata.version("transformers")},
        }

    def forward(self, x, return_aux=False, targets=None):
        spectrum = self.spectrogram(x).permute(0, 2, 1, 3).contiguous()
        logits = self.vit(pixel_values=self.batchnorm1(self.conv1(spectrum))).logits
        if return_aux:
            return {"logits": logits, "auxiliary_loss": logits.new_zeros(()), "aux_metrics": {}}
        return logits

    def binary_logit(self, x):
        logits = self(x)
        return logits[:, 1] - logits[:, 0]

    def pretrained_parameter_names(self):
        names = {"vit." + key for key in pretrained_layout(self.vit)}
        actual = dict(self.named_parameters())
        if not names <= actual.keys() or sum(actual[k].numel() for k in names) != PRETRAINED_PARAMETER_COUNT:
            raise RuntimeError("Pretrained parameter names do not cover the full encoder")
        return names

    def parameter_groups(self, backbone_lr, new_lr):
        names = self.pretrained_parameter_names()
        retained, new = [], []
        for name, value in self.named_parameters():
            (retained if name in names else new).append(value)
        if len({id(p) for p in retained + new}) != len(list(self.parameters())):
            raise RuntimeError("Optimizer parameter partition is incomplete or duplicated")
        return [{"params": retained, "lr": backbone_lr, "name": "ImageNet_encoder"},
                {"params": new, "lr": new_lr, "name": "new_EEG_parameters"}]

    def metadata(self):
        value = copy.deepcopy(self._initial_metadata)
        value["parameters"] = sum(p.numel() for p in self.parameters())
        value["trainable_parameters"] = sum(p.numel() for p in self.parameters() if p.requires_grad)
        value["pretrained_parameters"] = PRETRAINED_PARAMETER_COUNT
        value["new_parameters_count"] = PARAMETER_COUNT - PRETRAINED_PARAMETER_COUNT
        return value
