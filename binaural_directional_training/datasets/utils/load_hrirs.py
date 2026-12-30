from pathlib import Path
from math import gcd

import h5py
import numpy as np
from scipy.signal import resample_poly

from pyroomacoustics.doa.grid import GridSphere
from pyroomacoustics.directivities import MeasuredDirectivity, Rotation3D

ROOT = Path(__file__).resolve().parents[3] / "CIPIC" / "HRIRs"

def create_directivities(hrir, positions, fs):

    azimuth = np.deg2rad(positions[:, 0])
    colatitude = np.deg2rad(90 - positions[:, 1])

    grid = GridSphere(
        spherical_points=np.vstack([
            azimuth,
            colatitude
        ])
    )

    orientation = Rotation3D(
        [0], "z", degrees=True
    )

    directivities = [
        MeasuredDirectivity(
            orientation=orientation,
            grid=grid,
            impulse_responses=hrir[:, ear, :],
            fs=fs
        )
        for ear in range(2)
    ]

    return directivities

def get_hrirs(root: Path = ROOT, 
              fs_target: int = 16000):

    hrir_database = {}

    for path in sorted(root.rglob("*.sofa")):

        subject = path.stem

        with h5py.File(path, "r") as data:

            hrir = data["Data.IR"][:] #type: ignore
            positions = data["SourcePosition"][:] #type: ignore
            fs_original = int(data["Data.SamplingRate"][0]) #type: ignore

            # Make sure all IRs line up at t=0
            assert np.all(data["Data.Delay"][:] == 0), f"Nonzero delay found in {path.name}"  #type: ignore

        # Calculate resampling factors
        g = gcd(fs_original, fs_target)

        up = fs_target // g
        down = fs_original // g

        # Resample along the time axis
        hrir = resample_poly(hrir, up, down, axis=-1)

        # Preserve transfer function gain
        hrir *= fs_original / fs_target

        hrir = hrir.astype(np.float32)

        directivities = create_directivities(hrir, positions, fs_target)

        hrir_database[subject] = {
            "hrir": hrir,
            "positions": positions,
            "fs": fs_target,
            "directivities":directivities,
        }

    return hrir_database
