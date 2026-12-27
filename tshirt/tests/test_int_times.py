"""JWST time selection using small FITS files, without example downloads."""

import numpy as np
import pytest
from astropy.io import fits
from astropy.time import Time

from tshirt.pipeline import phot_pipeline


def observation(tmp_path, monkeypatch, numbers, times, header, plane=None):
    monkeypatch.setenv('TSHIRT_DATA', str(tmp_path))
    path = tmp_path / 'exposure.fits'
    primary = fits.PrimaryHDU()
    primary.header.update(header)
    data = np.ones((16, 16))
    if plane is not None:
        data = np.stack([data, 2 * data, 3 * data])
    hdus = [primary, fits.ImageHDU(data, name='SCI')]
    if numbers is not None:
        hdus.append(fits.BinTableHDU.from_columns([
            fits.Column(name='integration_number', format='J', array=numbers),
            fits.Column(name='int_mid_MJD_UTC', format='D', array=times),
        ], name='INT_TIMES'))
    fits.HDUList(hdus).writeto(path)
    params = dict(procFiles=str(path), FITSextension='SCI', HEADextension=0,
                  isCube=plane is not None, cubePlane=plane, nanTreatment='leave',
                  timingMethod='INT_TIMES', refStarPos=[[8, 8]], apRadius=2,
                  bkgSub=False, readNoise=1)
    return phot_pipeline.phot(directParam=params)


def test_split_integration(tmp_path, monkeypatch):
    # This segment starts after integration one. The selected row is not the first.
    phot = observation(tmp_path, monkeypatch, [321, 322], [59650.11, 59650.12],
                       {'ON_NINT': 322, 'INTSTART': 321, 'INTEND': 322})
    phot.cenArr = np.array([phot.param['refStarPos']])
    assert phot.phot_for_one_file(0)[0] == Time(59650.12, format='mjd', scale='utc').jd


def test_segment_cube(tmp_path, monkeypatch):
    phot = observation(tmp_path, monkeypatch, [9, 11, 10], [60000.1, 60000.3, 60000.2],
                       {'INTSTART': 9, 'INTEND': 11}, plane=1)
    phot.param['HEADextension'] = 'SCI'
    image, head, time = phot.getImg(phot.fileL[0], returnTime=True)
    assert np.all(image == 2)
    assert head['EXTNAME'] == 'SCI'
    assert time.scale == 'utc'
    assert time.mjd == 60000.2

    phot.param['cubePlane'] = -1
    _, _, time = phot.getImg(phot.fileL[0], returnTime=True)
    assert time.mjd == 60000.3


def test_single_row(tmp_path, monkeypatch):
    phot = observation(tmp_path, monkeypatch, [42], [60001.25], {})
    _, _, time = phot.getImg(phot.fileL[0], returnTime=True)
    assert time.mjd == 60001.25


@pytest.mark.parametrize('numbers,times,header,reason', [
    (None, None, {}, 'INT_TIMES'),
    ([], [], {}, 'empty'),
    ([0], [60000.1], {}, 'positive integration number'),
    ([1, 2], [60000.1, 60000.2], {}, 'ON_NINT'),
    ([1, 2], [60000.1, 60000.2], {'ON_NINT': 3}, 'integration 3'),
    ([1, 1], [60000.1, 60000.2], {'ON_NINT': 1}, 'integration 1'),
    ([1], [np.nan], {'ON_NINT': 1}, 'int_mid_MJD_UTC'),
])
def test_invalid_times(tmp_path, monkeypatch, numbers, times, header, reason):
    phot = observation(tmp_path, monkeypatch, numbers, times, header)
    with pytest.raises(ValueError, match=reason):
        phot.getImg(phot.fileL[0], returnTime=True)


def test_header_timing_still_works_without_table(tmp_path, monkeypatch):
    phot = observation(tmp_path, monkeypatch, None, None,
                       {'DATE-OBS': '2024-01-01', 'TIME-OBS': '00:00:00',
                        'ON_NINT': 2, 'TFRAME': 1, 'EFFINTTM': 9})
    phot.param['timingMethod'] = 'JWSTint'
    image, head = phot.getImg(phot.fileL[0])
    assert phot.get_date(head).isot == '2024-01-01T00:00:15.000'
