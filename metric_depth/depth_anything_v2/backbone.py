from .dinov2 import DINOv2
from .dinov2_layers.attention import set_attention_backend


DINOV3_ENCODERS = {
    'dinov3-vits16': ('vits', 'dinov3_vits16'),
    'dinov3-vitb16': ('vitb', 'dinov3_vitb16'),
    'dinov3-vitl16': ('vitl', 'dinov3_vitl16'),
    'dinov3-vitl16-sat493m': ('vitl', 'dinov3_vitl16'),
}
SATELLITE_ENCODER = 'dinov3-vitl16-sat493m'

MODEL_CONFIGS = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]},
}
MODEL_CONFIGS.update({
    encoder: dict(MODEL_CONFIGS[size], encoder=encoder)
    for encoder, (size, _) in DINOV3_ENCODERS.items()
})

INTERMEDIATE_LAYERS = {
    'vits': [2, 5, 8, 11],
    'vitb': [2, 5, 8, 11],
    'vitl': [4, 11, 17, 23],
    'vitg': [9, 19, 29, 39],
}


def default_image_size(encoder):
    return 528 if encoder in DINOV3_ENCODERS else 518


def valid_native_size(size, encoder):
    # Multiples of 14 are accepted for existing DINOv3 runs that used the padded path.
    return size > 0 and (size % 14 == 0 or (encoder in DINOV3_ENCODERS and size % 16 == 0))


def build_encoder(encoder):
    if encoder not in DINOV3_ENCODERS:
        return DINOv2(model_name=encoder), INTERMEDIATE_LAYERS[encoder]

    try:
        from dinov3.hub import backbones
    except ModuleNotFoundError as error:
        if error.name != 'dinov3':
            raise
        raise RuntimeError(
            'Add the official facebookresearch/dinov3 checkout to PYTHONPATH. '
            'See metric_depth/DINOV3_SLURM.md.'
        ) from error

    size, entrypoint = DINOV3_ENCODERS[encoder]
    weights = backbones.Weights.SAT493M if encoder == SATELLITE_ENCODER else backbones.Weights.LVD1689M
    # Select the official architecture, including the SAT-specific normalization
    # layers. Training, resume and inference load their own local state afterwards.
    backbone = getattr(backbones, entrypoint)(pretrained=False, weights=weights)
    return backbone, INTERMEDIATE_LAYERS[size]


def resolve_attention_backend(encoder, backend=None):
    if encoder in DINOV3_ENCODERS:
        if backend not in (None, 'sdpa'):
            raise ValueError('DINOv3 uses SDPA and requires --attention-backend sdpa')
        return 'sdpa'
    return backend or 'manual'


def set_model_attention_backend(model, backend=None):
    backend = resolve_attention_backend(model.encoder, backend)
    if model.encoder not in DINOV3_ENCODERS:
        set_attention_backend(model, backend)
