"""Cluster entry points: real-model GPU check and raw public-data download."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

def download(destination):
    from huggingface_hub import snapshot_download
    path = snapshot_download('Robbyant-Research/HumanGen', repo_type='dataset',
        local_dir=destination, allow_patterns=['robotwin_data/**', 'icl_configs/ICL_config_robotwin.json'],
        ignore_patterns=['**/latents/**'], max_workers=4)
    files = list(Path(path).rglob('*.parquet'))
    if not files:
        raise RuntimeError('Download produced no robot trajectory parquet files')
    print(json.dumps({'download': path, 'parquet_files': len(files),
        'note': 'Raw download only; EEF/state/time semantics still require validation.'}), flush=True)

def gpu_check(config_path, output):
    import torch
    from omegaconf import OmegaConf
    from accelerate.utils import set_seed
    from .runtime import make_model_config, build_model
    from .checkpoint import load_transfer
    settings = OmegaConf.load(config_path)
    set_seed(settings.seed)
    torch.cuda.set_device(0)
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=False)
    model = build_model(make_model_config(settings)).to('cuda')
    load_transfer(model, settings.pretrained_checkpoint, directory / 'initialization.json', settings.initialization)
    model.qwen_vl_interface.model.gradient_checkpointing_enable()
    model.qwen_vl_interface.model.config.use_cache = False
    model.train()
    # Synthetic data intentionally tests execution/numerics, not robot control.
    rng = np.random.default_rng(settings.seed)
    video = rng.integers(0, 256, (3, 8, 256, 256, 3), dtype=np.uint8)
    example = {'video': video, 'image': [Image.fromarray(frames[0]).resize((224, 224)) for frames in video],
        'lang': 'Move the object.', 'state': np.zeros((1, 16), np.float32),
        'action': np.zeros((7, 16), np.float32)}
    losses = model(examples=[example])
    loss = sum(losses.values())
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite GPU forward loss')
    loss.backward()
    gradients = {}
    for name in ('qwen_vl_interface', 'vj_predictor', 'action_model'):
        values = [parameter.grad for parameter in getattr(model, name).parameters() if parameter.grad is not None]
        if not values or any(not torch.isfinite(value).all() for value in values):
            raise RuntimeError(f'Missing/non-finite gradient in {name}')
        magnitude = sum(value.detach().float().abs().sum().item() for value in values)
        if magnitude == 0:
            raise RuntimeError(f'Zero gradient in {name}')
        gradients[name] = magnitude
    if any(parameter.grad is not None for parameter in model.vj_encoder.parameters()):
        raise RuntimeError('Frozen video encoder received gradients')
    model.zero_grad(set_to_none=True)
    model.eval()
    prediction = model.predict_action(batch_images=[example['image']], instructions=[example['lang']], state=np.zeros((1, 1, 16), np.float32))['normalized_actions']
    if prediction.shape != (1, 7, 16) or not np.isfinite(prediction).all():
        raise RuntimeError('Invalid GPU inference output')
    result = {'kind': 'synthetic_full_model_gpu_check', 'losses': {key: value.item() for key, value in losses.items()},
        'gradients_abs_sum': gradients, 'prediction_shape': list(prediction.shape),
        'peak_allocated_gib': torch.cuda.max_memory_allocated()/1024**3,
        'robot_control_validated': False}
    (directory / 'PASS.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['download', 'gpu'])
    parser.add_argument('--destination')
    parser.add_argument('--config')
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.mode == 'download':
        if not args.destination:
            parser.error('download requires --destination')
        download(args.destination)
    else:
        if not args.config or not args.output:
            parser.error('gpu requires --config and --output')
        gpu_check(args.config, args.output)

if __name__ == '__main__':
    main()
