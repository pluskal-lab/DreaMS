"""Prepare and run the matched DreaMS molecular-property regression experiment."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np


N_PEAKS = 100
N_PROPERTIES = 11
SEED = 3407
LR = 3e-5
BERTZ_THRESHOLDS = (0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def fit_scaling(training_targets):
    minimum = training_targets.min(axis=0)
    maximum = training_targets.max(axis=0)
    if np.any(maximum <= minimum):
        raise ValueError('Expected variation in all 11 training targets.')
    return minimum, maximum


def prepare(dataset, output):
    import h5py
    from rdkit import Chem, rdBase

    from dreams.definitions import FOLD, PRECURSOR_MZ, SMILES, SPECTRUM
    from dreams.utils.data import LabeledSpectraDataset, MSData, SpectrumPreprocessor
    from dreams.utils.dformats import DataFormatA
    from dreams.utils.mols import MolPropertyCalculator

    dformat = DataFormatA()
    preprocess = SpectrumPreprocessor(dformat=dformat, n_highest_peaks=N_PEAKS)
    calculator = MolPropertyCalculator()
    if len(calculator) != N_PROPERTIES:
        raise ValueError('Expected the 11 DreaMS properties.')
    labeled = LabeledSpectraDataset(MSData(dataset), 'mol_props', preprocess, dformat)

    with h5py.File(dataset, 'r') as source:
        def strings(name):
            column = source[name if name in source else name.upper()]
            return column.asstr()[:].reshape(-1)

        folds = np.char.lower(np.char.strip(strings(FOLD).astype(str)))
        smiles = strings(SMILES)
        fold_counts = {fold: int((folds == fold).sum()) for fold in np.unique(folds)}
        assigned_folds = set(fold_counts) - {'none'}
        if assigned_folds != {'train', 'val'} or len(labeled) != len(folds):
            raise ValueError(f'Expected train and val in the released Murcko split, found {fold_counts}.')
        precursors = source[PRECURSOR_MZ][:].reshape(-1)
        source_spectra = source[SPECTRUM]
        spectra = np.empty((len(folds), N_PEAKS + 1, 2), dtype=np.float32)
        targets = np.empty((len(folds), N_PROPERTIES), dtype=np.float64)
        connectivity = np.empty(len(folds), dtype='U14')
        eligible = np.zeros(len(folds), dtype=bool)
        properties = {}
        for start in range(0, len(folds), 1024):
            for row, spectrum in enumerate(source_spectra[start:start + 1024], start=start):
                mz = precursors[row]
                if (folds[row] == 'none' or not np.isfinite(mz) or mz <= 0 or not np.isfinite(spectrum).all()
                        or np.any(spectrum < 0)
                        or not np.any((spectrum[0] > 0) & (spectrum[1] > 0))):
                    continue
                name = smiles[row]
                if name not in properties:
                    mol = Chem.MolFromSmiles(name)
                    key = Chem.MolToInchiKey(mol).split('-', 1)[0] if mol and mol.GetNumAtoms() else ''
                    if key:
                        props = calculator.mol_to_props(mol)
                        properties[name] = (key, [props[p] for p in calculator.prop_names])
                    else:
                        properties[name] = ('', None)
                key, values = properties[name]
                if not key or not np.isfinite(values).all():
                    continue
                spectra[row] = preprocess(spectrum.astype(np.float32, copy=False), prec_mz=mz, high_form=False)
                targets[row] = values
                connectivity[row] = key
                eligible[row] = True

    train = eligible & (folds == 'train')
    holdout = eligible & (folds == 'val')
    overlaps = train & np.isin(connectivity, np.unique(connectivity[holdout]))
    train &= ~overlaps
    if not train.any() or not holdout.any():
        raise ValueError('Expected eligible spectra in both folds.')
    minimum, maximum = fit_scaling(targets[train])
    protocol = {
        'source': str(dataset), 'source_sha256': sha256(dataset),
        'rdkit_version': rdBase.rdkitVersion, 'peak_count_excluding_precursor': N_PEAKS,
        'original_fold_rows': fold_counts, 'excluded_unassigned_rows': fold_counts.get('none', 0),
        'excluded_ineligible_rows': {
            fold: int(((folds == fold) & ~eligible).sum()) for fold in ('train', 'val')
        },
        'excluded_train_rows_sharing_holdout_connectivity': int(overlaps.sum()),
        'train_rows': int(train.sum()), 'holdout_rows': int(holdout.sum()),
        'train_connectivity_groups': len(np.unique(connectivity[train])),
        'holdout_connectivity_groups': len(np.unique(connectivity[holdout])),
        'property_names': calculator.prop_names, 'min': minimum.tolist(), 'max': maximum.tolist(),
    }
    with output.open('xb') as handle:
        np.savez(handle, protocol=json.dumps(protocol),
                 train_spectra=spectra[train], train_targets=targets[train],
                 train_rows=np.flatnonzero(train), train_connectivity=connectivity[train],
                 holdout_spectra=spectra[holdout], holdout_targets=targets[holdout],
                 holdout_rows=np.flatnonzero(holdout), holdout_connectivity=connectivity[holdout])
    print(json.dumps(protocol, indent=2), flush=True)


def load_model(architecture, checkpoint_path, expected_step):
    import torch

    from dreams.models.dreams.dreams import DreaMS
    from dreams.models.heads.heads import RegressionHead

    template = torch.load(architecture, map_location='cpu', weights_only=False)
    if template['global_step'] != 200_000:
        raise ValueError('The shared architecture must come from the 200k intensity checkpoint.')
    hyperparameters = template['hyper_parameters']
    checkpoint = template if architecture == checkpoint_path else None
    del template
    if checkpoint is None:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    source_step = checkpoint.get('global_step')
    if expected_step is not None and source_step != expected_step:
        raise ValueError(f'{checkpoint_path} is at step {source_step}, expected {expected_step}.')
    backbone = DreaMS(**hyperparameters)
    backbone.load_state_dict(checkpoint['state_dict'], strict=True)
    del checkpoint
    torch.manual_seed(SEED)
    model = RegressionHead(backbone, lr=LR, weight_decay=0, sigmoid=False, out_dim=N_PROPERTIES)
    return model.cuda(), source_step


def score(model, spectra, batch_size):
    import torch

    model.eval()
    with torch.inference_mode():
        prediction = np.concatenate([
            model(batch.cuda()).cpu().numpy()
            for batch in torch.from_numpy(spectra).split(batch_size)
        ])
    if prediction.shape != (len(spectra), N_PROPERTIES) or not np.isfinite(prediction).all():
        raise ValueError(f'Invalid prediction array: {prediction.shape}.')
    return prediction


def summarize(prediction, targets, scale, names):
    absolute_error = np.abs(prediction - targets)
    bertz = names.index('BertzComplexity')
    truth = targets[:, bertz]
    thresholds = []
    for threshold in BERTZ_THRESHOLDS:
        selected = (truth >= threshold) & (truth > 0)
        error = absolute_error[selected, bertz] / truth[selected]
        thresholds.append({
            'minimum_true_bertz': threshold, 'n_spectra': int(selected.sum()),
            'mean_relative_error': float(error.mean()) if len(error) else None,
        })
    return {
        'n_spectra': len(targets),
        'mae': dict(zip(names, absolute_error.mean(axis=0).tolist())),
        'mean_normalized_mae': float((absolute_error / scale).mean()),
        'bertz_relative_error': thresholds,
    }


def verify_run(output, manifest, steps, batch_size):
    """Reproduce the scores and confirm the three arms used the staged holdout."""
    manifest_digest = sha256(manifest)
    with np.load(manifest, allow_pickle=False) as data:
        protocol = json.loads(data['protocol'].item())
        names = protocol['property_names']
        holdout = {key: data[f'holdout_{key}'] for key in ('rows', 'connectivity', 'targets')}
        training = data['train_targets']
        if np.intersect1d(data['train_connectivity'], holdout['connectivity']).size:
            raise ValueError('Training and holdout connectivity overlap.')
    minimum, maximum = fit_scaling(training)
    np.testing.assert_array_equal(minimum, protocol['min'], err_msg='Training minimum differs')
    np.testing.assert_array_equal(maximum, protocol['max'], err_msg='Training maximum differs')
    if len(names) != N_PROPERTIES or len(holdout['rows']) != protocol['holdout_rows']:
        raise ValueError('Manifest property or holdout count differs from its protocol.')

    expected = {
        'protocol': protocol, 'manifest_sha256': manifest_digest,
        'seed': SEED, 'learning_rate': LR, 'batch_size': batch_size, 'updates': steps,
        'selection': 'fixed final step',
    }
    architecture_digest = json.loads((output / 'intens_p/evaluation.json').read_text())[
        'provenance']['initial_checkpoint_sha256']
    expected['architecture_checkpoint_sha256'] = architecture_digest
    checkpoint_digests = set()
    scores = {}
    for arm in ('intens_p', 'rarity', 'published'):
        report = json.loads((output / arm / 'evaluation.json').read_text())
        provenance = report['provenance']
        for key, value in expected.items():
            if provenance[key] != value:
                raise ValueError(f'{arm}: mismatched {key}.')
        checkpoint = Path(provenance['initial_checkpoint'])
        if arm == 'published':
            if checkpoint.name != 'ssl_model.ckpt':
                raise ValueError(f'{arm}: unexpected checkpoint {checkpoint}.')
        elif checkpoint.parts[-2:] != (arm, 'last.ckpt') or provenance['initial_checkpoint_step'] != 200_000:
            raise ValueError(f'{arm}: unexpected 200k checkpoint {checkpoint}.')
        checkpoint_digests.add(provenance['initial_checkpoint_sha256'])

        with np.load(output / arm / 'predictions.npz', allow_pickle=False) as data:
            np.testing.assert_array_equal(data['property_names'], names, err_msg=f'{arm}: property names')
            for key, value in holdout.items():
                np.testing.assert_array_equal(data[key], value, err_msg=f'{arm}: holdout {key}')
            predictions = data['predictions']
        if predictions.shape != holdout['targets'].shape or not np.isfinite(predictions).all():
            raise ValueError(f'{arm}: invalid predictions.')
        computed = summarize(predictions, holdout['targets'], maximum - minimum, names)
        archived = report['holdout']
        if archived['n_spectra'] != computed['n_spectra'] or archived['mae'].keys() != computed['mae'].keys():
            raise ValueError(f'{arm}: wrong holdout size or property measures.')
        np.testing.assert_allclose([archived['mae'][key] for key in names], list(computed['mae'].values()),
                                   rtol=1e-10, atol=1e-12, err_msg=f'{arm}: property MAE')
        np.testing.assert_allclose(archived['mean_normalized_mae'], computed['mean_normalized_mae'],
                                   rtol=1e-10, atol=1e-12, err_msg=f'{arm}: mean normalized MAE')
        thresholds = archived['bertz_relative_error']
        if len(thresholds) != len(BERTZ_THRESHOLDS):
            raise ValueError(f'{arm}: missing Bertz thresholds.')
        for saved, measured in zip(thresholds, computed['bertz_relative_error']):
            for key in ('minimum_true_bertz', 'n_spectra'):
                if saved[key] != measured[key]:
                    raise ValueError(f'{arm}: wrong Bertz {key}.')
            if measured['mean_relative_error'] is None:
                if saved['mean_relative_error'] is not None:
                    raise ValueError(f'{arm}: nonempty Bertz error for empty subset.')
            else:
                np.testing.assert_allclose(saved['mean_relative_error'], measured['mean_relative_error'],
                                           rtol=1e-10, atol=1e-12, err_msg=f'{arm}: Bertz relative error')
        scores[arm] = {'n_spectra': computed['n_spectra'], 'mean_normalized_mae': computed['mean_normalized_mae']}
    if len(checkpoint_digests) != 3:
        raise ValueError('Expected one distinct starting checkpoint per arm.')
    print(json.dumps(scores, indent=2))


def run(args):
    import torch
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, TensorDataset

    if not torch.cuda.is_available():
        raise RuntimeError('An A100 GPU allocation is required.')
    torch.set_float32_matmul_precision('high')
    with np.load(args.manifest, allow_pickle=False) as data:
        protocol = json.loads(data['protocol'].item())
        minimum = np.asarray(protocol['min'])
        scale = np.asarray(protocol['max']) - minimum
        spectra = data['train_spectra']
        truth = data['train_targets']
    smoke_rows = 17 if args.smoke else 0
    end = len(spectra) - smoke_rows
    train = TensorDataset(torch.from_numpy(spectra[:end]),
                          torch.from_numpy(((truth[:end] - minimum) / scale).astype(np.float32)))
    if len(train) < args.batch_size:
        raise ValueError('Training fold is too small for the configured batch size.')
    torch.manual_seed(SEED)
    model, source_step = load_model(args.architecture, args.checkpoint, args.expected_step)
    torch.manual_seed(SEED)
    optimizer = model.configure_optimizers()
    batches = DataLoader(train, batch_size=args.batch_size, shuffle=True, drop_last=True,
                         generator=torch.Generator().manual_seed(SEED), pin_memory=True)

    model.train()
    step = 0
    started = time.monotonic()
    for _ in range(math.ceil(args.steps / len(batches))):
        for spec, targets in batches:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(spec.cuda(non_blocking=True))
            loss = F.mse_loss(prediction, targets.cuda(non_blocking=True))
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise ValueError(f'Nonfinite loss at update {step + 1}.')
            loss.backward()
            optimizer.step()
            step += 1
            if step == 1 or step % 100 == 0 or step == args.steps:
                print(f'update={step} loss={loss_value:.7g}', flush=True)
            if step == args.steps:
                break
    elapsed = time.monotonic() - started

    if args.smoke:
        prediction = score(model, spectra[end:], args.batch_size)
        print(f'SMOKE_OK updates={step} seconds={elapsed:.2f} shape={prediction.shape} '
              f'peak_cuda_gib={torch.cuda.max_memory_allocated() / 2**30:.2f}', flush=True)
        return

    provenance = {
        'initial_checkpoint': str(args.checkpoint), 'initial_checkpoint_step': source_step,
        'initial_checkpoint_sha256': sha256(args.checkpoint),
        'architecture_checkpoint': str(args.architecture),
        'architecture_checkpoint_sha256': sha256(args.architecture),
        'manifest': str(args.manifest), 'manifest_sha256': sha256(args.manifest),
        'protocol': protocol, 'seed': SEED, 'batch_size': args.batch_size, 'learning_rate': LR,
        'updates': step, 'selection': 'fixed final step', 'elapsed_training_seconds': elapsed,
        'final_training_batch_loss': loss_value, 'torch_version': str(torch.__version__),
    }
    with (args.output / 'final.pt').open('xb') as handle:
        torch.save({'model_state_dict': model.state_dict(), 'provenance': provenance}, handle)
    with np.load(args.manifest, allow_pickle=False) as data:
        truth = data['holdout_targets']
        prediction = score(model, data['holdout_spectra'], args.batch_size) * scale + minimum
        with (args.output / 'predictions.npz').open('xb') as handle:
            np.savez_compressed(handle, rows=data['holdout_rows'], connectivity=data['holdout_connectivity'],
                                property_names=protocol['property_names'], targets=truth, predictions=prediction)
    report = {'provenance': provenance,
              'holdout': summarize(prediction, truth, scale, protocol['property_names'])}
    write_json(args.output / 'evaluation.json', report)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('dataset', type=Path)
    prep.add_argument('manifest', type=Path)
    train = commands.add_parser('train')
    train.add_argument('manifest', type=Path)
    train.add_argument('architecture', type=Path)
    train.add_argument('checkpoint', type=Path)
    train.add_argument('output', type=Path)
    train.add_argument('--steps', type=int, required=True)
    train.add_argument('--batch-size', type=int, default=16)
    train.add_argument('--expected-step', type=int)
    train.add_argument('--smoke', action='store_true')
    verify = commands.add_parser('verify')
    verify.add_argument('manifest', type=Path)
    verify.add_argument('output', type=Path)
    verify.add_argument('--steps', type=int, required=True)
    verify.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    if args.command == 'prepare':
        if args.manifest.exists():
            parser.error(f'Manifest already exists: {args.manifest}')
        prepare(args.dataset, args.manifest)
    elif args.command == 'verify':
        verify_run(args.output, args.manifest, args.steps, args.batch_size)
    else:
        if args.steps < 1 or args.batch_size < 1:
            parser.error('Steps and batch size must be positive.')
        args.output.mkdir(parents=True)
        run(args)


if __name__ == '__main__':
    main()
