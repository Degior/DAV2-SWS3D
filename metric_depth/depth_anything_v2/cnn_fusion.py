import argparse
import hashlib

import torch
from torch import nn


class CNNFeatureFusion(nn.Module):
    model_name = 'edgenext_small.usi_in1k'

    def __init__(self, dpt_channels):
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError('CNN fusion requires timm==1.0.22') from exc

        # Weights are loaded explicitly from a local file, never downloaded by a worker.
        self.encoder = timm.create_model(self.model_name, pretrained=False, drop_path_rate=0.0)
        self.encoder.head = nn.Identity()
        self.channels = tuple(info['num_chs'] for info in self.encoder.feature_info)
        hidden = max(16, dpt_channels // 2)
        self.projections = nn.ModuleList([
            nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.GELU(), nn.Conv2d(hidden, dpt_channels, 1))
            for channels in self.channels
        ])
        for projection in self.projections:
            nn.init.zeros_(projection[-1].weight)
            nn.init.zeros_(projection[-1].bias)

    def forward(self, rgb):
        # Both encoders consume the same ImageNet-normalized RGB, without resizing it.
        features = self.encoder.forward_intermediates(rgb, intermediates_only=True)
        return [projection(feature) for projection, feature in zip(self.projections, features)]

    def load_pretrained(self, path):
        from timm.models.edgenext import checkpoint_filter_fn

        with torch.serialization.safe_globals([argparse.Namespace]):
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        state = checkpoint_filter_fn(checkpoint, self.encoder)
        state = {key: value for key, value in state.items() if not key.startswith('head.')}
        self.encoder.load_state_dict(state, strict=True)
        digest = hashlib.sha256()
        with open(path, 'rb') as file:
            for block in iter(lambda: file.read(1024 * 1024), b''):
                digest.update(block)
        return digest.hexdigest()
