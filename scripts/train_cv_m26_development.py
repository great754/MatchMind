"""Bounded, development-only M26 fit from the audited M27 human-label export.

This intentionally does not bypass the match-level split gate: when that gate
is blocked, this command can only create an explicitly non-evaluated local
training artifact.  It never registers a model for serving or reports an
accuracy/generalization score.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np

from src.serving.cv import digest
from src.vision.intelligent23.inputs import write
from src.vision.temporal26.model import ARCHITECTURE, build_model
from src.vision.temporal26.sampling import temporal_stack
from src.vision.temporal26.supervision import targets


DATA = Path('outputs/m27/temporal_human_only_v1.json')
INITIAL = Path('outputs/m22/pretrained/resnet18-f37072fd.pth')
OUTPUT = Path('outputs/m26/m27_development_fit_v1')
# CPU-only development fitting uses the same 4x output stride as M26's smoke
# test at a bounded 96x160 view; this is an optimization check, not an
# accuracy-resolution selection experiment.
OUTPUT_HW = (96, 160)


def _load_rows(data_path=DATA):
    data = json.loads(Path(data_path).read_text())
    if data.get('training_performed') is not False or data.get('promotion') != 'forbidden':
        raise ValueError('M27 export policy changed; refuse to fit')
    split = data.get('split', {})
    if split.get('status') != 'blocked':
        raise ValueError('This development-only trainer is only for a split-blocked M27 export')
    rows = [row for row in data['rows'] if row.get('eligible_for_training') and row['state'] in {'visible', 'not_visible'}]
    if not rows or any(row['recording_id'] == 'giroud' for row in rows):
        raise ValueError('Missing usable rows or protected Giroud row encountered')
    for row in rows:
        context = row.get('temporal_context')
        if not isinstance(context, list) or len(context) != 3:
            raise ValueError('Every fit row needs exactly three stored temporal frames')
        if any(int(item['frame']) > int(row['frame']) for item in context):
            raise ValueError('Future temporal frame detected')
        if context[-1]['frame'] != row['frame']:
            raise ValueError('Current temporal frame mismatch')
        for item in context:
            path = Path(item['path'])
            if not path.exists() or cv2.imread(str(path), cv2.IMREAD_COLOR) is None:
                raise ValueError('Stored temporal source image is unavailable: ' + str(path))
    return data, rows


class HumanTemporalRows:
    def __init__(self, rows, output_hw=OUTPUT_HW):
        self.rows = rows
        self.output_hw = output_hw

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import torch
        row = self.rows[index]
        width, height = row['width'], row['height']
        images = [cv2.imread(item['path'], cv2.IMREAD_COLOR) for item in row['temporal_context']]
        out_h, out_w = self.output_hw
        images = [cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_AREA) for image in images]
        box = None
        if row['state'] == 'visible':
            x, y, w, h = row['bbox']; box = [x * out_w / width, y * out_h / height, w * out_w / width, h * out_h / height]
        target = targets(row['state'], box, self.output_hw)
        return torch.from_numpy(temporal_stack(images)), {key: torch.from_numpy(value) for key, value in target.items()}


def loss(outputs, target):
    """Masked focal-style heatmap plus centre/size regression for human rows."""
    import torch
    from torch.nn import functional as F
    heat = target['heatmap']; valid = target['valid']; mask = target['mask']
    point_weight = 1.0 + heat * 24.0
    classification = F.binary_cross_entropy_with_logits(outputs['heatmap'], heat, reduction='none')
    classification = (classification * valid * point_weight).sum() / (valid * point_weight).sum().clamp_min(1.0)
    regression = mask.sum().clamp_min(1.0)
    offset = (F.smooth_l1_loss(outputs['offset'], target['offset'], reduction='none') * mask).sum() / regression
    size = (F.smooth_l1_loss(outputs['size'], target['size'], reduction='none') * mask).sum() / regression
    total = classification + 0.1 * (offset + size)
    if not torch.isfinite(total):
        raise ValueError('Non-finite M26 development loss')
    return total, {'classification': float(classification.detach().cpu()), 'offset': float(offset.detach().cpu()), 'size': float(size.detach().cpu())}


def run(*, epochs=1, output=OUTPUT, data_path=DATA):
    if not 1 <= epochs <= 6:
        raise ValueError('Development fit supports 1–6 bounded epochs')
    import torch
    from torch.utils.data import DataLoader
    output = Path(output)
    if output.exists():
        raise ValueError('Choose a fresh development output; never overwrite a prior fit')
    if not INITIAL.exists() or digest(INITIAL) != 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec':
        raise ValueError('Pinned ImageNet ResNet-18 initialization is unavailable or changed')
    data, rows = _load_rows(data_path)
    torch.set_num_threads(4); torch.manual_seed(20261129); random.seed(20261129); np.random.seed(20261129)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    output.mkdir(parents=True)
    snapshot = {'schema_version': 'cv-m26-m27-development-data-v1', 'source_export_sha256': digest(data_path), 'rows': rows,
                'fit_policy': 'completed human visible/not_visible labels only; uncertain/proposals excluded', 'reference_role': 'development_fit_only',
                'cross_match_evaluation': False, 'promotion': 'forbidden', 'giroud_excluded': True}
    write(output / 'dataset_snapshot.json', snapshot)
    manifest = {'schema_version': 'cv-m26-m27-development-fit-v1', 'architecture': ARCHITECTURE, 'epochs_requested': epochs,
                'device': device, 'input_hw': list(OUTPUT_HW), 'initial_checkpoint_sha256': digest(INITIAL),
                'dataset_snapshot_sha256': digest(output / 'dataset_snapshot.json'), 'training_rows': len(rows),
                'visible_rows': sum(row['state'] == 'visible' for row in rows), 'not_visible_rows': sum(row['state'] == 'not_visible' for row in rows),
                'original_match_groups': sorted({row['match_group'] for row in rows}), 'split_status': data['split']['status'],
                'cross_match_evaluation': False, 'selection_metric': None, 'promotion': 'forbidden', 'serving_integration': 'forbidden',
                'source_sha256': digest(__file__)}
    write(output / 'manifest.json', manifest)
    loader = DataLoader(HumanTemporalRows(rows), batch_size=2, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(20261129))
    model = build_model(INITIAL).to(device); optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=5e-4)
    history = []; started = time.perf_counter()
    for epoch in range(epochs):
        model.train(); totals = []; parts = []
        for images, target in loader:
            images = images.to(device); target = {key: value.to(device) for key, value in target.items()}
            optimizer.zero_grad(set_to_none=True); value, detail = loss(model(images), target); value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step(); totals.append(float(value.detach().cpu())); parts.append(detail)
        entry = {'epoch': epoch + 1, 'mean_training_loss': float(np.mean(totals)), 'mean_classification_loss': float(np.mean([part['classification'] for part in parts])),
                 'mean_offset_loss': float(np.mean([part['offset'] for part in parts])), 'mean_size_loss': float(np.mean([part['size'] for part in parts])),
                 'steps': len(totals), 'evaluation': 'not performed; whole-match split blocked'}
        history.append(entry); write(output / 'history.json', history); print('M26 DEVELOPMENT FIT', entry, flush=True)
    state = {'schema_version': 'cv-m26-m27-development-checkpoint-v1', 'architecture': ARCHITECTURE,
             'model': {key: value.detach().cpu() for key, value in model.state_dict().items()}, 'manifest_sha256': digest(output / 'manifest.json'),
             'dataset_snapshot_sha256': digest(output / 'dataset_snapshot.json'), 'history': history, 'promotion': 'forbidden', 'cross_match_evaluation': False}
    checkpoint = output / 'last.pt'; torch.save(state, checkpoint)
    result = {'checkpoint': str(checkpoint), 'checkpoint_sha256': digest(checkpoint), 'epochs_completed': len(history), 'seconds': time.perf_counter() - started,
              'training_rows': len(rows), 'history': history, 'interpretation': 'Development-only optimization completed without validation, model selection, cross-match evaluation, serving integration, or promotion.'}
    write(output / 'result.json', result); return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--epochs', type=int, default=1); parser.add_argument('--output', type=Path, default=OUTPUT); args = parser.parse_args()
    print(json.dumps(run(epochs=args.epochs, output=args.output), indent=2))
