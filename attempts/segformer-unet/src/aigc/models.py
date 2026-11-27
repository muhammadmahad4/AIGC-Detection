"""Model factory. Every architecture outputs logits of shape (B, 1, H, W) at input resolution."""

import segmentation_models_pytorch as smp
import torch.nn as nn


def build_model(cfg, pretrained=True):
    """cfg: the `model` section of a config. Set pretrained=False in test.ipynb (no internet there).
    cfg["highpass"]: add the SRM high-pass residual stem (E013) to the encoder's first convolution.
    cfg["extra_in"]: number of extra input channels after RGB (E015: 2 JPEG-trace maps), zero-init."""
    model = _build(cfg, pretrained)
    if cfg.get("highpass") and cfg.get("extra_in"):
        raise ValueError("highpass and extra_in together are not supported")
    if cfg.get("highpass"):
        from .highpass import add_highpass
        add_highpass(model)
    if cfg.get("extra_in"):
        from .highpass import add_extra_inputs
        add_extra_inputs(model, int(cfg["extra_in"]))
    return model


def _build(cfg, pretrained):
    arch = cfg["arch"]
    weights = cfg.get("encoder_weights", "imagenet") if pretrained else None

    if arch == "segformer":
        return smp.Segformer(encoder_name=cfg["encoder"], encoder_weights=weights, classes=1)
    if arch == "upernet":
        return smp.UPerNet(encoder_name=cfg["encoder"], encoder_weights=weights, classes=1)
    if arch == "unet":
        return smp.Unet(encoder_name=cfg["encoder"], encoder_weights=weights, classes=1)
    if arch == "dinov3_lora":
        # TODO (Track B): frozen DINOv3 ViT + LoRA on QKV + light conv decoder.
        # Reference: https://github.com/Irennnne/DINOv3-IML
        raise NotImplementedError("dinov3_lora is Track B's to implement")
    raise ValueError(f"Unknown arch: {arch}")


def count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
