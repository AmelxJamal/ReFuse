"""Exercise probe training on frozen representations from the experiment."""
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from refuse.core import LinearClassifier
from refuse.train import load_features, train


ROOT = Path(__file__).resolve().parents[1]


def test_prompt_training_on_paper_features(tmp_path):
    with np.load(ROOT / 'data/llada/feature_check.npz') as saved:
        features = saved['prompt_features']
        labels = saved['labels'].astype(int)
    for split in ('train', 'val'):
        np.savez(tmp_path / f'{split}.npz', prompt=features, labels=labels)
    result = train(tmp_path, 'prompt', tmp_path / 'probe', device='cpu')
    classifier = LinearClassifier(tmp_path / 'probe')
    predictions = classifier.score(features) >= .5
    assert result['best_val_f1'] == f1_score(labels, predictions, zero_division=0)
    with np.load(tmp_path / 'probe/scaler.npz') as scaler:
        np.testing.assert_array_equal(scaler['mean'], features.mean(axis=0, keepdims=True))
        expected = features.std(axis=0, keepdims=True)
        np.testing.assert_array_equal(scaler['std'], np.where(expected < 1e-6, 1, expected))
    checkpoint = torch.load(tmp_path / 'probe/probe.pt', map_location='cpu', weights_only=True)
    assert checkpoint['probe_modality'] == 'linear'
    assert 1 <= result['best_epoch'] <= 10


def test_response_cache_uses_first_sixteen_states(tmp_path):
    directory = tmp_path / 'train'
    directory.mkdir()
    features = np.arange(2 * 128 * 3, dtype=np.float16).reshape(2, 128, 3)
    np.save(directory / 'response_features.npy', features)
    np.save(directory / 'labels.npy', [0, 1])
    actual, labels = load_features(tmp_path, 'train', 'response', True)
    np.testing.assert_array_equal(actual, features[:, :16].reshape(32, 3))
    np.testing.assert_array_equal(labels, np.repeat([0, 1], 16))
