"""Create a separate final-training source copy with two reviewed evaluation fixes."""
import json
from pathlib import Path
import shutil
import tempfile

from common import EVAL_OVERLAYS, save_json, sha256, validate_config, verified_code_manifest

OUT = Path(__file__).resolve().parent


def main():
    config = validate_config(json.loads((OUT / 'protocol.json').read_text()))
    target = Path(config['code_path'])
    source = Path(config['run']) / 'code'
    legacy = Path(config['seed_source_root']) / 'code'
    for name, expected in EVAL_OVERLAYS.items():
        if sha256(legacy / name) != expected:
            raise RuntimeError('Reviewed evaluation overlay source changed: ' + name)
    if not target.exists():
        temporary = Path(tempfile.mkdtemp(prefix='.code-', dir=target.parent))
        shutil.copytree(source, temporary, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('.git', '__pycache__', '*.pyc'))
        for name in EVAL_OVERLAYS:
            shutil.copy2(legacy / name, temporary / name)
        temporary.rename(target)
    actual = verified_code_manifest(config)
    save_json(OUT / 'code_provenance.json', dict(training_source=str(source),
              evaluation_code=str(target), code_sha256=actual,
              overlays={name: dict(sha256=digest, source=str(legacy / name),
                        reason='Reviewed expert seed-filter and incremental bank fixes; no model/action changes')
                        for name, digest in EVAL_OVERLAYS.items()}))
    print(json.dumps(dict(state='VERIFIED', code_files=len(actual), overlays=list(EVAL_OVERLAYS))))


if __name__ == '__main__':
    main()
