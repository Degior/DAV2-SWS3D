import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import Compose

from .dinov2 import DINOv2
from .util.blocks import FeatureFusionBlock, _make_scratch
from .util.transform import Resize, NormalizeImage, PrepareForNet


def checkpoint_height_activation(checkpoint):
    args = checkpoint.get('args', {}) if isinstance(checkpoint, dict) else {}
    activation = args.get('height_activation')
    if activation is None:
        state = checkpoint.get('model', checkpoint) if isinstance(checkpoint, dict) else {}
        cnn = any(k.removeprefix('module.').startswith(
            ('depth_head.cnn_refinement.', 'depth_head.cnn_fusion.')) for k in state)
        activation = 'softplus' if cnn else 'sigmoid'
    if activation not in ('sigmoid', 'softplus'):
        raise ValueError(f'Unsupported checkpoint height activation: {activation}')
    return activation


def _make_fusion_block(features, use_bn, size=None):
    return FeatureFusionBlock(
        features,
        nn.ReLU(False),
        deconv=False,
        bn=use_bn,
        expand=False,
        align_corners=True,
        size=size,
    )


class ConvBlock(nn.Module):
    def __init__(self, in_feature, out_feature):
        super().__init__()

        self.conv_block = nn.Sequential(
            nn.Conv2d(in_feature, out_feature, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_feature),
            nn.ReLU(True)
        )

    def forward(self, x):
        return self.conv_block(x)


class CNNHeightRefinement(nn.Module):
    """Fuse pre-upsampling DPT features with a fine-to-coarse pyramid of normalized RGB."""
    def __init__(self, dpt_channels):
        super().__init__()
        self.rgb_full = self._block(3, 16)
        self.rgb_half = self._block(16, 32, stride=2)
        self.rgb_quarter = self._block(32, 64, stride=2)
        self.dpt_projection = nn.Conv2d(dpt_channels, 64, kernel_size=1)
        self.fuse_quarter = self._block(128, 64)
        self.fuse_half = self._block(96, 32)
        self.fuse_full = self._block(48, 16)
        self.output = nn.Conv2d(16, 1, kernel_size=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @staticmethod
    def _block(in_channels, out_channels, stride=1):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=stride),
            nn.ReLU(inplace=True),
        )

    @staticmethod
    def _fuse(features, skip, block):
        features = F.interpolate(features, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return block(torch.cat((features, skip), dim=1))

    def forward(self, rgb, shared):
        full = self.rgb_full(rgb)
        half = self.rgb_half(full)
        quarter = self.rgb_quarter(half)
        features = self._fuse(self.dpt_projection(shared), quarter, self.fuse_quarter)
        features = self._fuse(features, half, self.fuse_half)
        features = self._fuse(features, full, self.fuse_full)
        return self.output(features)


class DPTHead(nn.Module):
    def __init__(
            self,
            in_channels,
            features=256,
            use_bn=False,
            out_channels=[256, 512, 1024, 1024],
            use_clstoken=False,
            height_activation='sigmoid',
            predict_mag=False,
    ):
        super(DPTHead, self).__init__()

        self.use_clstoken = use_clstoken
        if height_activation not in ('sigmoid', 'softplus'):
            raise ValueError(f'Unsupported height activation: {height_activation}')

        self.projects = nn.ModuleList([
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channel,
                kernel_size=1,
                stride=1,
                padding=0,
            ) for out_channel in out_channels
        ])

        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(
                in_channels=out_channels[0],
                out_channels=out_channels[0],
                kernel_size=4,
                stride=4,
                padding=0),
            nn.ConvTranspose2d(
                in_channels=out_channels[1],
                out_channels=out_channels[1],
                kernel_size=2,
                stride=2,
                padding=0),
            nn.Identity(),
            nn.Conv2d(
                in_channels=out_channels[3],
                out_channels=out_channels[3],
                kernel_size=3,
                stride=2,
                padding=1)
        ])

        if use_clstoken:
            self.readout_projects = nn.ModuleList()
            for _ in range(len(self.projects)):
                self.readout_projects.append(
                    nn.Sequential(
                        nn.Linear(2 * in_channels, in_channels),
                        nn.GELU()))

        self.scratch = _make_scratch(
            out_channels,
            features,
            groups=1,
            expand=False,
        )

        self.scratch.stem_transpose = None

        self.scratch.refinenet1 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet2 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet3 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet4 = _make_fusion_block(features, use_bn)

        head_features_1 = features
        head_features_2 = 32

        self.scratch.output_conv1 = nn.Conv2d(head_features_1, head_features_1 // 2, kernel_size=3, stride=1, padding=1)
        self.scratch.output_conv2 = nn.Sequential(
            nn.Conv2d(head_features_1 // 2, head_features_2, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            nn.Conv2d(head_features_2, 1, kernel_size=1, stride=1, padding=0),
            nn.Softplus() if height_activation == 'softplus' else nn.Sigmoid()
        )

        self.mag_head = nn.Conv2d(head_features_1 // 2, 1, kernel_size=3, padding=1) if predict_mag else None
        self.cnn_refinement = None
        self.cnn_fusion = None

    def forward(self, out_features, patch_h, patch_w, rgb=None):
        out = []
        for i, x in enumerate(out_features):
            if self.use_clstoken:
                x, cls_token = x[0], x[1]
                readout = cls_token.unsqueeze(1).expand_as(x)
                x = self.readout_projects[i](torch.cat((x, readout), -1))
            else:
                x = x[0]

            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))

            x = self.projects[i](x)
            x = self.resize_layers[i](x)

            out.append(x)

        layer_1, layer_2, layer_3, layer_4 = out

        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)

        if self.cnn_fusion is not None:
            cnn_features = self.cnn_fusion(rgb)
            layer_1_rn, layer_2_rn, layer_3_rn, layer_4_rn = [
                dpt + F.interpolate(cnn, size=dpt.shape[-2:], mode='bilinear', align_corners=False)
                for dpt, cnn in zip((layer_1_rn, layer_2_rn, layer_3_rn, layer_4_rn), cnn_features)
            ]

        path_4 = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        path_3 = self.scratch.refinenet3(path_4, layer_3_rn, size=layer_2_rn.shape[2:])
        path_2 = self.scratch.refinenet2(path_3, layer_2_rn, size=layer_1_rn.shape[2:])
        path_1 = self.scratch.refinenet1(path_2, layer_1_rn)

        shared = self.scratch.output_conv1(path_1)
        size = (patch_h * 14, patch_w * 14)
        depth_features = F.interpolate(shared, size, mode="bilinear", align_corners=True)
        output_conv = self.scratch.output_conv2
        if self.cnn_refinement is None:
            depth = output_conv(depth_features)
        else:
            # Keep the original output_conv2 state keys for strict Base checkpoint transfer.
            logits = output_conv[2](output_conv[1](output_conv[0](depth_features)))
            depth = output_conv[3](logits + self.cnn_refinement(rgb, shared))
        if self.mag_head is None:
            return depth

        mag = F.interpolate(self.mag_head(shared), size, mode="bilinear", align_corners=True)
        return depth, F.softplus(mag)


class DepthAnythingV2(nn.Module):
    _predict_mag = False

    def __init__(
            self,
            encoder='vitl',
            features=256,
            out_channels=[256, 512, 1024, 1024],
            use_bn=False,
            use_clstoken=False,
            max_depth=20.0,
            height_activation='sigmoid',
    ):
        super(DepthAnythingV2, self).__init__()

        self.intermediate_layer_idx = {
            'vits': [2, 5, 8, 11],
            'vitb': [2, 5, 8, 11],
            'vitl': [4, 11, 17, 23],
            'vitg': [9, 19, 29, 39]
        }

        self.max_depth = max_depth
        self.height_activation = height_activation

        self.encoder = encoder
        self.pretrained = DINOv2(model_name=encoder)

        self.depth_head = DPTHead(self.pretrained.embed_dim, features, use_bn, out_channels=out_channels,
                                  use_clstoken=use_clstoken, height_activation=height_activation,
                                  predict_mag=self._predict_mag)

    def _encode(self, x):
        return self.pretrained.get_intermediate_layers(
            x, self.intermediate_layer_idx[self.encoder], return_class_token=True,
        )

    def _height(self, depth):
        if self.height_activation == 'sigmoid':
            depth = depth * self.max_depth
        return depth.squeeze(1)

    def forward(self, x):
        patch_h, patch_w = x.shape[-2] // 14, x.shape[-1] // 14
        return self._height(self.depth_head(self._encode(x), patch_h, patch_w))

    @torch.no_grad()
    def infer_image(self, raw_image, input_size=518):
        image, (h, w) = self.image2tensor(raw_image, input_size)

        output = self.forward(image)
        depth = output['depth'] if isinstance(output, dict) else output

        depth = F.interpolate(depth[:, None], (h, w), mode="bilinear", align_corners=True)[0, 0]

        return depth.cpu().numpy()

    def image2tensor(self, raw_image, input_size=518):
        transform = Compose([
            Resize(
                width=input_size,
                height=input_size,
                resize_target=False,
                keep_aspect_ratio=True,
                ensure_multiple_of=14,
                resize_method='lower_bound',
                image_interpolation_method=cv2.INTER_CUBIC,
            ),
            NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            PrepareForNet(),
        ])

        h, w = raw_image.shape[:2]

        image = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB) / 255.0

        image = transform({'image': image})['image']
        image = torch.from_numpy(image).unsqueeze(0)

        image = image.to(next(self.parameters()).device)

        return image, (h, w)


class DepthAnythingV2CNNRefinement(DepthAnythingV2):
    def __init__(self, *args, height_activation='softplus', **kwargs):
        if height_activation != 'softplus':
            raise ValueError('CNN height refinement requires Softplus height activation')
        super().__init__(*args, height_activation=height_activation, **kwargs)
        with torch.random.fork_rng(devices=[]):
            self.depth_head.cnn_refinement = CNNHeightRefinement(self.depth_head.scratch.output_conv1.out_channels)

    def forward(self, x):
        patch_h, patch_w = x.shape[-2] // 14, x.shape[-1] // 14
        return self._height(self.depth_head(self._encode(x), patch_h, patch_w, rgb=x))


class DepthAnythingV2CNNFusion(DepthAnythingV2):
    def __init__(self, *args, height_activation='softplus', **kwargs):
        if height_activation != 'softplus':
            raise ValueError('CNN feature fusion requires Softplus height activation')
        super().__init__(*args, height_activation=height_activation, **kwargs)
        from .cnn_fusion import CNNFeatureFusion

        with torch.random.fork_rng(devices=[]):
            self.depth_head.cnn_fusion = CNNFeatureFusion(self.depth_head.scratch.layer1_rn.out_channels)

    def forward(self, x):
        patch_h, patch_w = x.shape[-2] // 14, x.shape[-1] // 14
        return self._height(self.depth_head(self._encode(x), patch_h, patch_w, rgb=x))


class AttnPool1D(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.score = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1)
        )

    def forward(self, tokens):
        weights = self.score(tokens)
        weights = torch.softmax(weights, dim=1)
        return (tokens * weights).sum(dim=1)


class MultiScaleAttnHead(nn.Module):
    def __init__(
            self,
            embed_dim,
            hidden_dim=512,
            num_layers=4,
            out_dim=1,
            dropout=0.1
    ):
        super().__init__()

        self.num_layers = num_layers

        self.patch_proj = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, hidden_dim),
                nn.GELU()
            )
            for _ in range(num_layers)
        ])

        self.cls_proj = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, hidden_dim),
                nn.GELU()
            )
            for _ in range(num_layers)
        ])

        self.attn_pool = nn.ModuleList([
            AttnPool1D(hidden_dim)
            for _ in range(num_layers)
        ])

        self.fuse = nn.Sequential(
            nn.LayerNorm(hidden_dim * num_layers * 2),
            nn.Linear(hidden_dim * num_layers * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, out_dim)
        )

    def forward(self, features):
        pooled_features = []

        for i, feat in enumerate(features):
            patch_tokens, cls_token = feat

            patch_tokens = self.patch_proj[i](patch_tokens)
            cls_token = self.cls_proj[i](cls_token)

            patch_global = self.attn_pool[i](patch_tokens)

            pooled_features.append(cls_token)
            pooled_features.append(patch_global)

        global_feat = torch.cat(pooled_features, dim=-1)
        return self.fuse(global_feat)


class DepthAnythingV2MagScale(DepthAnythingV2):
    _predict_mag = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.scale_head = MultiScaleAttnHead(
            embed_dim=self.pretrained.embed_dim,
            num_layers=len(self.intermediate_layer_idx[self.encoder]),
        )

    def forward(self, x):
        patch_h, patch_w = x.shape[-2] // 14, x.shape[-1] // 14
        features = self._encode(x)
        depth, mag = self.depth_head(features, patch_h, patch_w)
        scale = F.softplus(self.scale_head(features)).squeeze(1)
        return {'depth': self._height(depth), 'mag': mag.squeeze(1), 'scale': scale}


def height_model_class(state):
    if 'depth_head.mag_head.weight' in state:
        return DepthAnythingV2MagScale
    if any(key.startswith(('scale_head.', 'angle_head.')) for key in state):
        return DepthAnythingV2withHeads
    if any(key.startswith('depth_head.cnn_refinement.') for key in state):
        return DepthAnythingV2CNNRefinement
    if any(key.startswith('depth_head.cnn_fusion.') for key in state):
        return DepthAnythingV2CNNFusion
    return DepthAnythingV2


class DepthAnythingV2withHeads(nn.Module):
    def __init__(
            self,
            encoder='vitl',
            features=256,
            out_channels=[256, 512, 1024, 1024],
            use_bn=False,
            use_clstoken=True,
            max_depth=20.0,
            head_hidden_dim=512,
            head_dropout=0.1,
            height_activation='sigmoid'
    ):
        super(DepthAnythingV2withHeads, self).__init__()

        self.intermediate_layer_idx = {
            'vits': [2, 5, 8, 11],
            'vitb': [2, 5, 8, 11],
            'vitl': [4, 11, 17, 23],
            'vitg': [9, 19, 29, 39]
        }

        self.max_depth = max_depth
        self.height_activation = height_activation
        self.encoder = encoder

        self.pretrained = DINOv2(model_name=encoder)

        self.depth_head = DPTHead(
            self.pretrained.embed_dim,
            features,
            use_bn,
            out_channels=out_channels,
            use_clstoken=use_clstoken,
            height_activation=height_activation
        )

        embed_dim = self.pretrained.embed_dim
        num_aux_layers = len(self.intermediate_layer_idx[encoder])

        self.scale_head = MultiScaleAttnHead(
            embed_dim=embed_dim,
            hidden_dim=head_hidden_dim,
            num_layers=num_aux_layers,
            out_dim=1,
            dropout=head_dropout
        )

        self.angle_head = MultiScaleAttnHead(
            embed_dim=embed_dim,
            hidden_dim=head_hidden_dim,
            num_layers=num_aux_layers,
            out_dim=2,
            dropout=head_dropout
        )

    def forward(self, x):
        patch_h, patch_w = x.shape[-2] // 14, x.shape[-1] // 14

        features = self.pretrained.get_intermediate_layers(
            x,
            self.intermediate_layer_idx[self.encoder],
            return_class_token=True
        )

        depth = self.depth_head(features, patch_h, patch_w)
        if self.height_activation == 'sigmoid':
            depth = depth * self.max_depth
        depth = depth.squeeze(1)

        log_scale = self.scale_head(features).squeeze(1)

        angle_vec = self.angle_head(features)
        angle_vec = F.normalize(angle_vec, p=2, dim=-1, eps=1e-6)

        angle = torch.atan2(angle_vec[:, 0], angle_vec[:, 1])
        angle = angle % (2 * torch.pi)

        return {
            "depth": depth,
            "scale": log_scale,
            "angle": angle,
            "angle_vec": angle_vec,
        }

    @torch.no_grad()
    def infer_image(self, raw_image, input_size=518):
        image, (h, w) = self.image2tensor(raw_image, input_size)

        outputs = self.forward(image)
        depth = outputs["depth"]

        depth = F.interpolate(
            depth[:, None],
            (h, w),
            mode="bilinear",
            align_corners=True
        )[0, 0]

        return depth.cpu().numpy()

    def image2tensor(self, raw_image, input_size=518):
        transform = Compose([
            Resize(
                width=input_size,
                height=input_size,
                resize_target=False,
                keep_aspect_ratio=True,
                ensure_multiple_of=14,
                resize_method='lower_bound',
                image_interpolation_method=cv2.INTER_CUBIC,
            ),
            NormalizeImage(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            PrepareForNet(),
        ])

        h, w = raw_image.shape[:2]

        image = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB) / 255.0
        image = transform({'image': image})['image']
        image = torch.from_numpy(image).unsqueeze(0)

        image = image.to(next(self.parameters()).device)

        return image, (h, w)
