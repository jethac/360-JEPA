import argparse
from pathlib import Path

import torch
import yaml

from pano_jepa.data import normalize, read_erp
from pano_jepa.models import encoder, save_weights


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description='Extract a dense grid from a single 2:1 RGB panorama.')
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = (
        encoder(yaml.safe_load(args.config.read_text()), args.checkpoint)
        .eval()
        .to(device)
    )
    rgb = read_erp(args.image).unsqueeze(0).to(device)
    tokens = model(normalize(rgb))
    grid = tokens.reshape(16, 32, -1).float().cpu()
    if not torch.isfinite(grid).all():
        raise ValueError("Non-finite features")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.suffix == ".safetensors":
        save_weights(args.output, {"features": grid})
    else:
        torch.save(grid, args.output)
    print(args.output, tuple(grid.shape))


if __name__ == "__main__":
    main()
