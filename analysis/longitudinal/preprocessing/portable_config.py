"""Reads the local configuration (paths, participant order, lesion side) for preprocess.py and save_metrics.py."""
from pathlib import Path
import argparse
import json
import os

parser = argparse.ArgumentParser(description='EEG preprocessing for the longitudinal analysis.')
parser.add_argument('--config', type=Path, required=True)
args = parser.parse_args()
config_path = args.config.resolve()
CFG = json.loads(config_path.read_text(encoding='utf-8-sig'))
for key in ('base_dir', 'epochs_dir', 'metrics_dir'):
    value = Path(CFG[key]).expanduser()
    CFG[key] = str((config_path.parent / value).resolve() if not value.is_absolute() else value.resolve())
if not CFG['participant_order'] or not set(CFG['right_hemisphere_impaired']).issubset(CFG['participant_order']):
    raise ValueError('Supply participants and reviewed lesion-side metadata in the local config')
# Keep MNE's runtime config away from a shared user profile; source data untouched.
runtime = Path(CFG['metrics_dir']).parent / '.mne_runtime'
runtime.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('_MNE_FAKE_HOME_DIR', str(runtime))
os.environ.setdefault('MNE_LOGGING_LEVEL', 'WARNING')
