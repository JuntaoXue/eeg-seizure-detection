"""EEGViT adapted to CHB-MIT windows.

Follows the EEGViT design of Yang & Modesitt (KDD 2023, https://arxiv.org/abs/2308.00454,
reference code https://github.com/ruiqiRichard/EEGViT):

1. A temporal Conv2d with kernel = stride = (1, k) acts as a learned filter bank, turning
   (1, channels, time) into (256 filters, channels, time / k).
2. BatchNorm over the 256 filter maps.
3. An ImageNet-pretrained ViT-Base (google/vit-base-patch16-224) whose patch embedding is
   replaced by a depthwise Conv2d (groups = 256) with patch size (rows, 1). Each token
   summarises a block of `rows` EEG channels at one time step. Position embeddings
   and the patch projection are re-initialised because their shapes change.
4. A head of Linear(768, 1000) -> Dropout(0.1) -> Linear(1000, 2).

Changes for CHB-MIT: the original EEGEyeNet input is 129 channels x 500 samples at
500 Hz, with a (1, 36) temporal kernel and (8, 1) patches. Here the input is 18 bipolar
channels x 512 samples (4 s at 128 Hz). The temporal kernel is (1, 16), which spans
125 ms (the original's 36 samples at 500 Hz span 72 ms), and patches are (6, 1). That
gives a 3 x 32 = 96-token grid that uses all 18 channels: (8, 1) would drop 2 of them.
The reference code passes ``False`` as BatchNorm's eps; the default eps is used here.
"""
from __future__ import annotations

import torch
from torch import nn

VIT_CHECKPOINT = "google/vit-base-patch16-224"


class EEGViT(nn.Module):
    def __init__(self, n_channels: int = 18, n_samples: int = 512, temporal_kernel: int = 16,
                 n_filters: int = 256, patch_rows: int = 6, pretrained: bool = True,
                 n_classes: int = 2, checkpoint: str = VIT_CHECKPOINT):
        super().__init__()
        from transformers import ViTConfig, ViTForImageClassification

        if n_channels % patch_rows:
            raise ValueError(f"patch_rows={patch_rows} must divide n_channels={n_channels}")
        if n_samples % temporal_kernel:
            raise ValueError(f"temporal_kernel={temporal_kernel} must divide n_samples={n_samples}")
        width = n_samples // temporal_kernel

        self.conv1 = nn.Conv2d(1, n_filters, kernel_size=(1, temporal_kernel),
                               stride=(1, temporal_kernel), bias=False)
        self.batchnorm1 = nn.BatchNorm2d(n_filters)

        if pretrained:
            config = ViTConfig.from_pretrained(checkpoint)
        else:
            config = ViTConfig(hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
                               intermediate_size=3072, hidden_dropout_prob=0.1,
                               attention_probs_dropout_prob=0.1, initializer_range=0.02)
        config.num_channels = n_filters
        config.image_size = (n_channels, width)
        config.patch_size = (patch_rows, 1)
        if config.hidden_size % n_filters:
            raise ValueError("hidden_size must be a multiple of n_filters for the depthwise patch embedding")

        if pretrained:
            vit = ViTForImageClassification.from_pretrained(checkpoint, config=config,
                                                            ignore_mismatched_sizes=True)
        else:
            vit = ViTForImageClassification(config)
        vit.vit.embeddings.patch_embeddings.projection = nn.Conv2d(
            n_filters, config.hidden_size, kernel_size=(patch_rows, 1), stride=(patch_rows, 1),
            groups=n_filters)
        vit.classifier = nn.Sequential(
            nn.Linear(config.hidden_size, 1000), nn.Dropout(p=0.1), nn.Linear(1000, n_classes))
        self.vit = vit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, 1, channels, samples) -> logits (batch, n_classes)."""
        x = self.batchnorm1(self.conv1(x))
        return self.vit(pixel_values=x).logits
