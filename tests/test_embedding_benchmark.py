import json

import h5py
import numpy as np

from cluster_continued.benchmark_embeddings import prepare, precursor_mass_subset, summarize


def test_prepare_saves_matched_distinct_pairs(tmp_path):
    dataset = tmp_path / 'massspecgym.hdf5'
    molecules = ['C' * n + end for n in range(1, 8) for end in ('O', 'N', 'F', 'Cl', 'Br', 'C#N')]
    # Include a duplicate spectrum, a training row, and a sodium adduct.
    smiles = molecules + [molecules[0], 'c1ccccc1', 'c1ccncc1']
    spectra = np.tile(np.array([[40., 50., 60.], [0.3, 0.5, 1.0]]), (len(smiles), 1, 1))
    with h5py.File(dataset, 'w') as file:
        file['spectrum'] = spectra
        file['precursor_mz'] = np.full(len(smiles), 200.)
        file['smiles'] = np.asarray(smiles, dtype='S')
        file['fold'] = np.asarray(['val'] * (len(molecules) + 1) + ['train', 'val'], dtype='S')
        file['adduct'] = np.asarray(['[M+H]+'] * (len(molecules) + 2) + ['[M+Na]+'], dtype='S')

    first = tmp_path / 'first.npz'
    second = tmp_path / 'second.npz'
    for path in (first, second):
        prepare(dataset, path, n_pairs=100, max_molecules=80)
    with np.load(first, allow_pickle=False) as a, np.load(second, allow_pickle=False) as b:
        for field in a.files:
            np.testing.assert_array_equal(a[field], b[field])
        protocol = json.loads(a['protocol'].item())
        assert protocol['fold'] == 'val'
        assert protocol['candidate_molecules'] == len(molecules)
        assert sum(protocol['tanimoto_bin_counts']) == 100
        assert np.max(a['rows']) <= len(molecules)
        pairs = np.sort(a['rows'][a['pair_indices']].T, axis=1)
        assert len(np.unique(pairs, axis=0)) == 100
        assert np.all(pairs[:, 0] < pairs[:, 1])
        assert a['spectra'].shape == (len(a['rows']), 2, 3)


def test_reported_pearson_and_pair_bootstrap():
    tanimoto = np.linspace(0, 1, 20)
    result = summarize(tanimoto, 1 - tanimoto)
    assert np.isclose(result['pearson_r'], -1.0)
    np.testing.assert_allclose(result['pair_bootstrap_95pct'], [-1.0, -1.0])


def test_precursor_mass_quartile_uses_stable_ties_and_negative_gap():
    precursors = 350. + np.concatenate(([0], np.repeat(np.arange(1, 51), 2)))
    left = np.zeros(100, dtype=int)
    right = np.arange(100, 0, -1)
    tanimoto = 1. - (precursors[right] - precursors[left]) / 100.

    closest, result = precursor_mass_subset(precursors, left, right, tanimoto)

    assert set(closest) == {74, *range(76, 100)}
    assert result['closest_pairs'] == 25
    assert result['closest_spectra'] == 26
    assert result['closest_max_gap_da'] == 13.
    for metric in result['mass_only_vs_tanimoto'].values():
        assert np.isclose(metric['pearson_r'], 1.)
