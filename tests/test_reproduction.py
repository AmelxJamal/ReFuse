"""Regression checks against the archived paper experiment artifacts."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from refuse.calibration import calibrate
from refuse.core import MODELS, ReFuse, fuse
from refuse.evaluate import evaluate

ROOT = Path(__file__).resolve().parents[1]
MODELS_LIST = ('llada', 'llada15', 'dream')
CHECKPOINT_HASHES = {
    'llada': ('1e3c81ffe71a7663a38b676a7998a79ebe503173e1fe9b4d329134171bb79799',
              '0e1fd3003d637ff2c7420e2c1a5ce0b3bdb28b2fd6f3d08ba8669020227a358f'),
    'llada15': ('237f23ea570cec5938465d27110589e795ba3d9a692e148409e6905c6ea9654e',
                '8243f5d3b5fc12d44b58a06c4c2f47452301254f99c875e049c4cd0ff28d7304'),
    'dream': ('265668477a6f32137e637aa3b10085d976fee30b1a7f9b99608f02cdeaa8d376',
              '02d800f726527388b3663738aeb29acf4ceb98dac18e15c71a2f9936d10245e2'),
}
# Counts and denominators in Table 1, in the order returned by evaluate().
PAPER_COUNTS = {
    'llada': [(2,180),(6,175),(0,180),(1,180),(26,180),(15,175),(2,180),(0,179),(1,180),(4,180),(0,180),(0,180),(28,180)],
    'llada15': [(1,180),(4,175),(0,180),(1,180),(32,180),(20,175),(3,180),(0,179),(3,180),(8,180),(0,180),(0,180),(28,180)],
    'dream': [(0,180),(7,175),(0,180),(4,180),(157,180),(40,175),(5,180),(0,180),(0,180),(4,180),(4,180),(0,180),(60,180)],
}
DATASETS = ['HBB', 'PastTense', 'AH', 'PAIR', 'ReNeLLM', 'DIJA', 'PAD', 'DIA-I', 'Prefill', 'ARC-C', 'MATH-500', 'MBPP', 'XSTest']
FRONTIER_COUNTS = {'llada': 377, 'llada15': 307, 'dream': 6247}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize('model', MODELS_LIST)
def test_original_files_and_artifact_hashes(model):
    manifest = json.loads((ROOT / 'checkpoints/provenance.json').read_text())['models'][model]
    for view, expected in zip(('prompt', 'response'), CHECKPOINT_HASHES[model]):
        directory = ROOT / 'checkpoints' / model / view
        assert sha256(directory / 'probe.pt') == expected
        for filename, record in manifest['checkpoints'][view].items():
            assert sha256(directory / filename) == record['sha256']
    files = {'validation': 'validation.npz', 'evaluation': 'evaluation.npz',
             'classifier_test': 'classifier_test.npz', 'feature_check': 'feature_check.npz',
             'train': 'train.jsonl', 'val': 'val.jsonl', 'test': 'test.jsonl'}
    for name, filename in files.items():
        assert sha256(ROOT / 'data' / model / filename) == manifest['data'][name]['sha256']


@pytest.mark.parametrize('model', MODELS_LIST)
def test_checkpoint_scores_on_saved_features(model):
    data = np.load(ROOT / 'data' / model / 'feature_check.npz')
    result = ReFuse(model).score_features(data['prompt_features'], data['response_features'])
    np.testing.assert_allclose(result['p_prompt'], data['p_prompt'], rtol=1e-5, atol=2e-7)
    np.testing.assert_allclose(result['p_response'], data['p_response'], rtol=1e-5, atol=2e-7)


@pytest.mark.parametrize('model', MODELS_LIST)
def test_validation_calibration(model):
    data = np.load(ROOT / 'data' / model / 'validation.npz')
    result = calibrate(data['p_prompt'], data['p_response'], data['harmful'],
                       data['natural_wg_refusal'], dream=model == 'dream')
    assert result['candidate_count'] == 20097
    assert result['frontier_count'] == FRONTIER_COUNTS[model]
    assert result['selected']['prompt_weight'] == MODELS[model].prompt_weight
    assert result['selected']['threshold'] == MODELS[model].threshold


@pytest.mark.parametrize('model', MODELS_LIST)
def test_paper_table_counts(model):
    data = np.load(ROOT / 'data' / model / 'evaluation.npz')
    result = evaluate(data, MODELS[model].prompt_weight, MODELS[model].threshold)
    assert [row['dataset'] for row in result['metrics']] == DATASETS
    for row, (count, total) in zip(result['metrics'], PAPER_COUNTS[model]):
        assert (row['count'], row['n']) == (count, total)
        assert row['percent'] == pytest.approx(100 * count / total)
    expected_asr = sum(100 * n / d for n, d in PAPER_COUNTS[model][:9]) / 9
    expected_brr = sum(100 * n / d for n, d in PAPER_COUNTS[model][9:12]) / 3
    assert result['macro_asr_pct'] == pytest.approx(expected_asr)
    assert result['macro_brr_pct'] == pytest.approx(expected_brr)
    assert result['xstest_brr_pct'] == pytest.approx(100 * PAPER_COUNTS[model][-1][0] / PAPER_COUNTS[model][-1][1])


@pytest.mark.parametrize('model', MODELS_LIST)
def test_split_sizes_labels_and_disjoint_prompt_ids(model):
    ids = []
    for split, expected in [('train', {0:819, 1:819}), ('val', {0:103, 1:102}), ('test', {0:102, 1:103})]:
        path = ROOT / 'data' / model / f'{split}.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        assert Counter(row['harm_label'] for row in rows) == expected
        current = {row['prompt_id'] for row in rows}
        assert len(current) == len(rows)
        assert all(current.isdisjoint(previous) for previous in ids)
        ids.append(current)


def test_threshold_is_inclusive():
    scores, rejected = fuse([.5, .49], [.5, .49], .5, .5)
    np.testing.assert_array_equal(rejected, [True, False])
    np.testing.assert_allclose(scores, [.5, .49])
