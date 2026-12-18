import argparse
from pathlib import Path

import yaml

from pano_jepa.models import encoder


def export_hf(config_path: Path | None, checkpoint: Path | None, output: Path, dino_dir: Path | None = None):
    if config_path is not None:
        cfg = yaml.safe_load(config_path.read_text())
    else:
        cfg = {"backbone": "dinov3"}
    if dino_dir is not None:
        cfg["dino_dir"] = str(dino_dir)
    if cfg.get("backbone", "dinov3") != "dinov3":
        raise ValueError("export_hf.py supports DINOv3ViTModel backbones")

    model = encoder(cfg, checkpoint).eval()
    output.mkdir(parents=True, exist_ok=True)
    model.body.save_pretrained(output, safe_serialization=True)
    return output


def main():
    parser = argparse.ArgumentParser(
        description="Export a 360-JEPA DINOv3 checkpoint to Hugging Face safetensors format."
    )
    parser.add_argument("--config", type=Path, help="Training/inference YAML config.")
    parser.add_argument("--checkpoint", type=Path, help="Student checkpoint (.pt, .pth, or .safetensors).")
    parser.add_argument("--dino-dir", type=Path, help="Optional base DINOv3 Hugging Face directory.")
    parser.add_argument("--output", type=Path, required=True, help="Destination Hugging Face directory.")
    args = parser.parse_args()
    out = export_hf(args.config, args.checkpoint, args.output, args.dino_dir)
    print(f"Exported Hugging Face safetensors model to {out}")


if __name__ == "__main__":
    main()
