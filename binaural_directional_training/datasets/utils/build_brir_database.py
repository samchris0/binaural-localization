import numpy as np
import torch
import json
import argparse
import os

from pathlib import Path
from scipy.io import wavfile
from scipy.stats import qmc
from tqdm import tqdm

if __package__:
    from .room_simulation import create_room
    from .load_hrirs import get_hrirs
else:
    from room_simulation import create_room
    from load_hrirs import get_hrirs

def main():
    project_root = Path(__file__).resolve().parents[3]
    subject_directory = project_root / "CIPIC" / "HRIRs"
    
    parser = argparse.ArgumentParser()
    parser.add_argument("database_path")
    
    args = parser.parse_args()

    database_path = Path(args.database_path)

    with open(database_path / "config.json") as f:
        config = json.load(f)
    
    sample_rate = config.get("sample_rate", 16000)
    hrirs = get_hrirs(root=subject_directory, fs_target=sample_rate)

    receiver_position = config["receiver_position"]
    room_dimensions = config.get("room_dimensions", [6.0, 5.0, 3.0])
    
    plan = load_or_create_plan(database_path, config, hrirs) 

    for sample in tqdm(plan, desc="Generating BRIRs"):
        subject = sample["subject_id"]
        rt60 = sample["rt60_target"]
        idx = sample["brir_idx"]
        azimuth = sample["azimuth"]
        distance = sample["distance"]

        output_path = (
            database_path
            / subject
            / f"rt_{rt60:.3f}"
            / f"brir_{idx:04d}.npz"
        )

        if is_completed(output_path, sample):
            continue
        
        subject_data = hrirs[subject]

        make_sample(subject,idx,rt60,subject_data,receiver_position,azimuth,distance,room_dimensions,output_path)


def is_completed(path, planned_sample):
    if not path.exists():
        return False

    try:
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(data["metadata"].item())
            brir = data["brir"]

            if not all(
                metadata.get(key) == value
                for key, value in planned_sample.items()
            ):
                return False

            if (
                brir.ndim != 2
                or brir.shape[0] != 2
                or brir.shape[1] == 0
                or brir.shape[1] != metadata.get("n_samples")
                or not np.issubdtype(brir.dtype, np.floating)
                or not np.isfinite(brir).all()
            ):
                return False

        return True

    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        print(f"Invalid saved BRIR: {path}: {error}")
        return False


def load_or_create_plan(database_path, config, hrirs):

    plan_path = database_path / "simulation_plan.json"

    if plan_path.exists():

        print("Loading existing simulation plan")

        with open(plan_path) as f:
            saved = json.load(f)

        if saved["config"] != config:
            raise ValueError(
                "Configuration has changed since the "
                "simulation plan was generated."
            )

        return saved["samples"]

    print("Creating new simulation plan")

    plan = create_simulation_plan(config, hrirs)

    save_json_atomic(
        plan_path,
        {
            "config": config,
            "samples": plan
        }
    )

    return plan


def save_json_atomic(path, data):

    path = Path(path)
    temp_path = path.with_suffix(".json.tmp")

    with open(temp_path, "w") as f:

        json.dump(data, f, indent=4)

        f.flush()
        os.fsync(f.fileno())

    os.replace(temp_path, path)


def create_simulation_plan(config,hrirs):
    
    rng = np.random.default_rng(config.get("random_seed",42))
    distance_range = config.get("distance_range",[1,2])
    n_positions = config.get("positions_per_group",[36, 3])
    rt60_values = config.get("rt60_values", [0.0, 0.25, 0.5, 0.75, 1.0])
    num_subjects = config.get("num_subjects",36)

    subjects = select_subjects(num_subjects,rng,hrirs)

    plan = []

    for subject in subjects:
        for rt60 in rt60_values:

            positions = sample_source_positions(rng,distance_range,n_positions)
            
            for idx, (azimuth, distance) in enumerate(positions):
                plan.append({
                    "subject_id": subject,
                    "brir_idx": int(idx),
                    "rt60_target": float(rt60),
                    "azimuth": float(azimuth),
                    "distance": float(distance),
                })

    return plan


def select_subjects(max_subjects, rng, hrirs):

    all_subjects = sorted(hrirs.keys())

    size = min(max_subjects, len(all_subjects))

    return rng.choice(
        all_subjects,
        size=size,
        replace=False
    ).tolist()


def sample_source_positions(rng, distance_range, n_positions):
    sampler = qmc.LatinHypercube(d=2,rng=rng)

    samples = sampler.random(n=n_positions[0]*n_positions[1])

    return qmc.scale(
        samples,
        [0, distance_range[0]],
        [360, distance_range[1]]
    )


def make_sample(subject,idx,rt60,subject_data,receiver_position,azimuth,distance,room_dimensions,output_path):

    dir_left, dir_right = subject_data["directivities"]

    # create room
    room = create_room(
        rt60,
        room_dim=room_dimensions,
    )

    source_pos = find_position(receiver_position, azimuth, distance)

    room.add_source(
        source_pos
    )
    
    # add receiver
    room.add_microphone(
        receiver_position,
        directivity=dir_left
    )

    room.add_microphone(
        receiver_position,
        directivity=dir_right
    )
    
    # generate samples
    room.compute_rir()
    
    h_left = room.rir[0][0] #type: ignore
    h_right = room.rir[1][0] #type: ignore

    n_samples = max(len(h_left), len(h_right))

    brir = np.zeros((2, n_samples), dtype=np.float32)

    brir[0, :len(h_left)] = h_left
    brir[1, :len(h_right)] = h_right

    metadata = {
        "brir_idx": int(idx),
        "subject_id": str(subject),
        "azimuth": float(azimuth),
        "distance": float(distance),
        "rt60_target": float(rt60),
        "n_samples": int(brir.shape[-1]),
        "source_position": source_pos.tolist(),
        "receiver_position": receiver_position,
        "room_dimensions": room.shoebox_dim.tolist(),
        "max_order": int(room.max_order),
        "fs": int(room.fs)
    }
    
    save_brir_atomic(
        output_path,
        brir,
        metadata
    )


def save_brir_atomic(path, brir, metadata):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_suffix(".npz.tmp")

    with open(temp_path, "wb") as f:

        np.savez(
            f,
            brir=brir,
            metadata=json.dumps(metadata)
        )

        f.flush()
        os.fsync(f.fileno())

    os.replace(temp_path, path)


def find_position(receiver_position, azimuth, distance):

        theta = np.deg2rad(azimuth)

        direction = np.array([
            np.cos(theta),
            np.sin(theta),
            0
        ])

        position = receiver_position + distance * direction

        return position


if __name__ == "__main__":
    #build_brir_database()
    main()