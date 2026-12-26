"""Compare frozen DreaMS embeddings with molecular similarity on one fixed pair set."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from dreams.definitions import ADDUCT, FOLD, PRECURSOR_MZ, SMILES, SPECTRUM

N_PAIRS = 5_000
MAX_MOLECULES = 3_000
N_BINS = 40
SEED = 3402
N_BOOTSTRAPS = 1_000


def balanced_pairs(fingerprints, rng, n_pairs):
    """Sample distinct pairs as evenly as possible across occupied Tanimoto bins."""
    from rdkit import DataStructs

    left, right = np.triu_indices(len(fingerprints), k=1)
    if len(left) < n_pairs:
        raise ValueError(f'Only {len(left)} candidate pairs are available for {n_pairs} requested pairs.')
    similarity = np.empty(len(left), dtype=np.float64)
    start = 0
    for i, fingerprint in enumerate(fingerprints[:-1]):
        values = DataStructs.BulkTanimotoSimilarity(fingerprint, fingerprints[i + 1:])
        similarity[start:start + len(values)] = values
        start += len(values)

    bins = np.minimum((similarity * N_BINS).astype(np.int32), N_BINS - 1)
    capacity = np.bincount(bins, minlength=N_BINS)
    # Find the largest equal quota that fits, then distribute the leftover slots.
    lo, hi = 0, n_pairs + 1
    while hi - lo > 1:
        quota = (lo + hi) // 2
        if np.minimum(capacity, quota).sum() <= n_pairs:
            lo = quota
        else:
            hi = quota
    quota = np.minimum(capacity, lo)
    extra = rng.permutation(np.flatnonzero(capacity > quota))[:n_pairs - quota.sum()]
    quota[extra] += 1
    picks = np.concatenate([
        rng.choice(np.flatnonzero(bins == i), size=take, replace=False)
        for i, take in enumerate(quota) if take
    ])
    return left[picks], right[picks], similarity[picks], quota


def prepare(dataset, output, n_pairs, max_molecules):
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdFingerprintGenerator

    rng = np.random.default_rng(SEED)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    selected, fingerprints, seen = [], [], set()
    with h5py.File(dataset, 'r') as data:
        fold_col = FOLD if FOLD in data else FOLD.upper()
        folds = data[fold_col].asstr()[:].reshape(-1)
        fold_name = next((name for name in ('test', 'val', 'validation') if name in folds), None)
        if fold_name is None:
            raise ValueError(f'Expected a labeled holdout fold, found {np.unique(folds).tolist()}.')
        adducts = data[ADDUCT if ADDUCT in data else ADDUCT.upper()].asstr()[:].reshape(-1)
        precursors = data[PRECURSOR_MZ][:].reshape(-1)
        eligible = np.flatnonzero((folds == fold_name) & (adducts == '[M+H]+')
                                  & np.isfinite(precursors) & (precursors > 0))
        smiles = data[SMILES if SMILES in data else SMILES.upper()].asstr()[:].reshape(-1)
        for idx in rng.permutation(eligible):
            mol = Chem.MolFromSmiles(smiles[idx])
            if mol is None or not mol.GetNumAtoms():
                continue
            key = Chem.MolToInchiKey(mol).split('-', 1)[0]
            if not key or key in seen:
                continue
            seen.add(key)
            selected.append(idx)
            fingerprints.append(generator.GetFingerprint(mol))
            if len(selected) == max_molecules:
                break

        left, right, tanimoto, histogram = balanced_pairs(fingerprints, rng, n_pairs)
        chosen_rows = np.asarray(selected)[np.stack([left, right])]
        rows, pair_indices = np.unique(chosen_rows, return_inverse=True)
        spectra = data[SPECTRUM][rows].astype(np.float32, copy=False)

    if not np.isfinite(spectra).all() or np.any(np.max(spectra[:, 1], axis=1) <= 0):
        raise ValueError('The benchmark contains a nonfinite or empty spectrum.')
    protocol = {
        'dataset': str(dataset), 'fold_column': fold_col, 'fold': fold_name, 'adduct': '[M+H]+',
        'seed': SEED, 'fingerprint_bits': 4096, 'fingerprint_radius': 2, 'rdkit_version': rdBase.rdkitVersion,
        'candidate_molecules': len(selected), 'spectra_used': len(rows), 'pairs': len(tanimoto),
        'tanimoto_bin_width': 1 / N_BINS, 'tanimoto_bin_counts': histogram.tolist(),
    }
    # Exclusive creation keeps the original shared manifest intact if a job is retried.
    with output.open('xb') as file:
        np.savez_compressed(file, rows=rows, pair_indices=pair_indices.reshape(chosen_rows.shape),
                            precursor_mz=precursors[rows], spectra=spectra, tanimoto=tanimoto,
                            protocol=json.dumps(protocol))
    print(json.dumps(protocol, indent=2), flush=True)


def pearson_rows(a, b):
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    return np.sum(a * b, axis=-1) / np.sqrt(np.sum(a * a, axis=-1) * np.sum(b * b, axis=-1))


def summarize(tanimoto, scores):
    if not np.isfinite(scores).all() or np.ptp(scores) == 0 or np.ptp(tanimoto) == 0:
        raise ValueError('Pearson correlation requires finite, nonconstant similarities.')
    rng = np.random.default_rng(SEED)
    bootstraps = []
    for _ in range(N_BOOTSTRAPS // 50):
        sample = rng.integers(len(tanimoto), size=(50, len(tanimoto)))
        bootstraps.extend(pearson_rows(tanimoto[sample], scores[sample]))
    return {
        'pearson_r': float(pearson_rows(tanimoto, scores)),
        'pair_bootstrap_95pct': np.percentile(bootstraps, [2.5, 97.5]).tolist(),
    }


def precursor_mass_subset(precursors, left, right, tanimoto):
    """Select the nearest quarter by precursor gap, with ties in manifest order."""
    precursors = np.asarray(precursors, dtype=np.float64)
    gap = np.abs(precursors[left] - precursors[right])
    closest = np.argsort(gap, kind='stable')[:len(gap) // 4]
    if len(closest) < 2:
        raise ValueError('The precursor-mass control requires at least eight pairs.')
    return closest, {
        'selection': 'closest quarter by absolute precursor m/z gap, ties in manifest order',
        'reference_similarity': 'negative absolute precursor m/z gap',
        'all_pairs': len(gap),
        'closest_pairs': len(closest),
        'closest_spectra': int(np.unique(np.concatenate([left[closest], right[closest]])).size),
        'closest_median_gap_da': float(np.median(gap[closest])),
        'closest_max_gap_da': float(gap[closest].max()),
        'mass_only_vs_tanimoto': {
            'all_pairs': summarize(tanimoto, -gap),
            'closest_quartile': summarize(tanimoto[closest], -gap[closest]),
        },
    }


def score(benchmark, runs, output, batch_size, arms, expected_step, precursor_mass_control=False):
    import torch

    from dreams.models.dreams.dreams import DreaMS
    from dreams.utils.data import SpectrumPreprocessor
    from dreams.utils.dformats import DataFormatA

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in the embedding evaluation job.')
    with np.load(benchmark, allow_pickle=False) as data:
        protocol = json.loads(data['protocol'].item())
        tanimoto = data['tanimoto']
        left, right = data['pair_indices']
        precursors = data['precursor_mz']
        preproc = SpectrumPreprocessor(dformat=DataFormatA(), n_highest_peaks=60)
        spectra = torch.from_numpy(np.stack([
            preproc(spec, prec_mz=mz, high_form=False, augment=False)
            for spec, mz in zip(data['spectra'], precursors)
        ]))

    if precursor_mass_control:
        closest, mass_control = precursor_mass_subset(precursors, left, right, tanimoto)

    results = {}
    for arm in arms:
        path = runs / arm / 'last.ckpt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        step = checkpoint['global_step']
        if step != expected_step:
            raise ValueError(f'{path} is at step {step}, expected {expected_step}.')
        model = DreaMS(**checkpoint['hyper_parameters'])
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        del checkpoint
        model.cuda().eval()
        with torch.inference_mode():
            embeddings = np.concatenate([
                model(batch.cuda())[:, 0].float().cpu().numpy() for batch in spectra.split(batch_size)
            ]).astype(np.float64)
        del model

        norms = np.linalg.norm(embeddings, axis=1)
        if np.any(norms == 0) or not np.isfinite(norms).all():
            raise ValueError(f'{arm} produced zero or nonfinite embeddings.')
        a, b = embeddings[left], embeddings[right]
        cosine = np.einsum('ij,ij->i', a, b) / (norms[left] * norms[right])
        distance = np.linalg.norm(a - b, axis=1)
        # An identical embedding pair has zero Euclidean distance.
        inverse_distance = 1 / np.maximum(distance, 1e-12)
        results[arm] = {
            'checkpoint': str(path), 'global_step': step,
            'cosine_vs_tanimoto': summarize(tanimoto, cosine),
            'inverse_euclidean_vs_tanimoto': summarize(tanimoto, inverse_distance),
            'zero_distance_pairs': int(np.count_nonzero(distance == 0)),
        }
        if precursor_mass_control:
            results[arm]['closest_precursor_quartile'] = {
                'cosine_vs_tanimoto': summarize(tanimoto[closest], cosine[closest]),
                'inverse_euclidean_vs_tanimoto': summarize(tanimoto[closest], inverse_distance[closest]),
            }
        print(f'{arm}: cosine vs Tanimoto r={results[arm]["cosine_vs_tanimoto"]["pearson_r"]:.4f}', flush=True)

    report = {
        'benchmark_sha256': hashlib.sha256(benchmark.read_bytes()).hexdigest(),
        'protocol': protocol, 'pair_bootstrap_resamples': N_BOOTSTRAPS, 'metrics': results,
    }
    if precursor_mass_control:
        report['precursor_mass_control'] = mass_control
    with output.open('x') as file:
        json.dump(report, file, indent=2)
        file.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('dataset', type=Path)
    prep.add_argument('output', type=Path)
    prep.add_argument('--n-pairs', type=int, default=N_PAIRS)
    prep.add_argument('--max-molecules', type=int, default=MAX_MOLECULES)
    evaluate = commands.add_parser('score')
    evaluate.add_argument('benchmark', type=Path)
    evaluate.add_argument('runs', type=Path)
    evaluate.add_argument('output', type=Path)
    evaluate.add_argument('arms', nargs='+', choices=['intens_p', 'rarity', 'rarity_only', 'error_weighted', 'uniform'])
    evaluate.add_argument('--batch-size', type=int, default=32)
    evaluate.add_argument('--expected-step', type=int, default=50_000)
    evaluate.add_argument('--precursor-mass-control', action='store_true')
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.dataset, args.output, args.n_pairs, args.max_molecules)
    else:
        score(args.benchmark, args.runs, args.output, args.batch_size, args.arms, args.expected_step,
              precursor_mass_control=args.precursor_mass_control)


if __name__ == '__main__':
    main()
