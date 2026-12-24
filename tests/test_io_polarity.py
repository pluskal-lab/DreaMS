import warnings

import numpy as np
import pyopenms as pyms
import pytest

import dreams.utils.io as io
from dreams.utils.data import MSData

# MS2 scans written to the test file, in order
POLARITIES = ['positive', 'positive', 'negative', 'negative', 'unknown']
CODES = [1, 1, 0, 0, -1]


@pytest.fixture
def mixed_mzml(tmp_path):
    """mzML with one MS1 + one MS2 scan per entry of POLARITIES."""
    pyms_pol = {
        'positive': pyms.IonSource.Polarity.POSITIVE,
        'negative': pyms.IonSource.Polarity.NEGATIVE,
        'unknown': pyms.IonSource.Polarity.POLNULL,
    }
    exp = pyms.MSExperiment()
    for i, pol in enumerate(POLARITIES):
        for level in (1, 2):
            spec = pyms.MSSpectrum()
            spec.setMSLevel(level)
            spec.setRT(10.0 * i + level)
            spec.setNativeID(f'scan={2 * i + level}')
            if level == 1:
                spec.set_peaks((np.array([150.0, 250.0, 350.0]), np.array([1e5, 2e5, 3e5])))
            else:
                spec.set_peaks((np.array([50.0 + i, 80.0, 120.0, 180.0]), np.array([1e3, 5e3, 2e3, 8e2])))
                prec = pyms.Precursor()
                prec.setMZ(250.0 + i)
                prec.setCharge(1)
                spec.setPrecursors([prec])
            settings = spec.getInstrumentSettings()
            settings.setPolarity(pyms_pol[pol])
            spec.setInstrumentSettings(settings)
            exp.addSpectrum(spec)
    pth = tmp_path / 'mixed.mzML'
    pyms.MzMLFile().store(str(pth), exp)
    return pth


def test_polarity_encoding_is_the_same_with_and_without_store_extra(mixed_mzml, tmp_path):
    with pytest.warns(UserWarning, match='both positive'):
        df = io.read_mzml(mixed_mzml)
    assert df['polarity'].tolist() == CODES

    logger = io.setup_logger(str(tmp_path / 'extra.log'), log_name='extra')
    df_extra = io.read_mzml(mixed_mzml, store_extra=True, logger=logger)
    assert df_extra['polarity'].tolist() == CODES


@pytest.mark.parametrize('polarity, expected_scans', [('positive', [2, 4]), ('negative', [6, 8])])
def test_polarity_filter(mixed_mzml, polarity, expected_scans):
    with warnings.catch_warnings():
        warnings.simplefilter('error')  # filtered loads must not warn
        df = io.read_mzml(mixed_mzml, polarity=polarity)
    assert df['scan_number'].tolist() == expected_scans
    assert set(df['polarity']) == {io.POLARITY_CODES[polarity]}


def test_invalid_polarity_raises(mixed_mzml):
    with pytest.raises(ValueError, match='polarity must be'):
        io.read_mzml(mixed_mzml, polarity='neg')


def test_msdata_from_mzml_stores_encoded_polarity(mixed_mzml, tmp_path):
    with pytest.warns(UserWarning):
        msdata = MSData.from_mzml(mixed_mzml, output_pth=tmp_path / 'all.hdf5')
    assert msdata.get_values('polarity').tolist() == CODES

    negative = MSData.from_mzml(mixed_mzml, output_pth=tmp_path / 'neg.hdf5', polarity='negative')
    assert negative.get_values('polarity').tolist() == [0, 0]
