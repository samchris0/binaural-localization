import json

import numpy as np
import torch

from pathlib import Path
from scipy.io import wavfile
from scipy.signal import fftconvolve

from pyroomacoustics.directivities import MeasuredDirectivityFile
from pyroomacoustics.doa.grid import GridSphere

from .utils.room_simulation import create_room
from .utils.load_hrirs import get_hrirs

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _project_path(path):
    """Resolve relative dataset paths against the project root."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path

class SampleDataset(torch.utils.data.Dataset):

    def __init__(self, speech_datasets, brir_database, rng: np.random.Generator,
                 validation_seed=None):
        
        self.validation_seed = validation_seed
        self.rng = rng
        database_path = _project_path(brir_database)
        plan_path = database_path / "simulation_plan.json"
        if not plan_path.is_file():
            raise ValueError(f"BRIR simulation plan does not exist: {plan_path}")
        with plan_path.open() as f:
            plan = json.load(f)
        
        # Each group shares the same subject and room. Only completed files are
        # included, so an interrupted database build can still be used.
        groups = {}
        for sample in plan["samples"]:
            rt = sample["rt60_target"]
            path = (database_path / sample["subject_id"] / f"rt_{rt:.3f}"
                    / f"brir_{sample['brir_idx']:04d}.npz")
            if path.is_file():
                groups.setdefault((sample["subject_id"], rt), []).append((path, sample))
        if not groups:
            raise ValueError(f"No matching BRIR files found in {database_path}")
        self.brir_groups = list(groups.items())

        self.audio_filenames = []
        for config in speech_datasets:
            self.audio_filenames.extend(_project_path(config["path"]).rglob("*.wav"))
        self.audio_filenames = sorted(self.audio_filenames)

    @staticmethod
    def _load_brir(entry, fs):
        path, planned = entry
        with np.load(path, allow_pickle=False) as data:
            brir = data["brir"]
            metadata = json.loads(data["metadata"].item())
        if any(metadata.get(key) != value for key, value in planned.items()):
            raise ValueError(f"BRIR metadata does not match the plan: {path}")
        if (brir.ndim != 2 or brir.shape[0] != 2 or brir.shape[1] == 0
                or brir.shape[1] != metadata.get("n_samples")
                or not np.issubdtype(brir.dtype, np.floating)
                or not np.isfinite(brir).all()):
            raise ValueError(f"Invalid BRIR array: {path}")
        if metadata.get("fs") != fs:
            raise ValueError(f"BRIR sample rate does not match speech ({fs} Hz): {path}")
        return brir, metadata

    @staticmethod
    def _apply_brir(signal, brir):
        return np.stack([fftconvolve(signal, ear, mode="full") for ear in brir])

    # return angular separation
    def _angular_separation(self, a, b):
        return abs((a - b + 180) % 360 - 180)

    def _generate_pink_noise(self, n_samples, fs, rng):

        # Generate white Gaussian noise
        white = rng.standard_normal(n_samples)

        # Transform to frequency domain
        spectrum = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n_samples, d=1/fs)

        # Construct pink noise spectral weighting
        weights = np.zeros_like(freqs)
        weights[1:] = 1 / np.sqrt(freqs[1:])

        # Shape the spectrum
        spectrum *= weights

        # Transform back to time domain
        pink = np.fft.irfft(spectrum, n=n_samples)

        # Normalize to unit RMS
        pink /= np.sqrt(np.mean(pink**2))

        return pink.astype(np.float32)

    def __len__(self):
        return len(self.audio_filenames)

    def __getitem__(self, idx):
        if self.validation_seed is None:
            item_rng = self.rng
        else:
            seed = np.random.SeedSequence([self.validation_seed, idx])
            item_rng = np.random.default_rng(seed)

        return self._getitem_impl(idx,item_rng)

    def _getitem_impl(self, idx, rng):
        for _ in range(16):
            sample = self._make_sample(idx,rng)

            if sample is not None:
                return sample

            idx = rng.integers(len(self))

        raise RuntimeError(
            "Could not produce a valid audio sample after 16 attempts"
        )

    def _make_sample(self,
                    idx,
                    rng,
                    ):

        (subject, rt), entries = self.brir_groups[rng.integers(len(self.brir_groups))]

        train_voice = self.audio_filenames[idx]
        # TIMIT converted audio files are named like SA1.WAV.wav.
        transcript_name = train_voice.stem
        if transcript_name.lower().endswith('.wav'):
            transcript_name = Path(transcript_name).stem
        train_transcript = train_voice.with_name(transcript_name + '.TXT')
        if not train_transcript.exists():
            train_transcript = train_voice.with_name(transcript_name + '.txt')
        fs, speech_audio = wavfile.read(train_voice)
        
        assert fs == 16000, "Speech Audio Not 16kHz As Expected"
        if speech_audio.dtype != np.int16:
            raise ValueError(f"Expected 16-bit integer audio: {train_voice}")

        speech_audio = speech_audio.astype(np.float32) / 32768.0

        # reduce audio clip to 1 second long
        if len(speech_audio) >= fs:
            start = rng.integers(len(speech_audio) - fs + 1)
            speech_audio = speech_audio[start:start + fs]
        else:
            padding = [(0, fs - len(speech_audio))] + [(0, 0)] * (speech_audio.ndim - 1)
            speech_audio = np.pad(speech_audio, padding)

        # check speech clip is not silent
        speech_power = np.mean(speech_audio ** 2)
        if not np.isfinite(speech_power) or speech_power < 1e-10:
            return None

        if speech_audio.ndim != 1:
            raise ValueError(f"Expected mono speech audio: {train_voice}")

        n_interference = rng.choice([0, 1, 2], p=[0.3, 0.4, 0.3])
        speech_brir, speech_info = self._load_brir(entries[rng.integers(len(entries))], fs)
        speech_az = speech_info["azimuth"]
        speech_dist = speech_info["distance"]
        speech_image = self._apply_brir(speech_audio, speech_brir)

        noise_images = []
        interferences = []
        for _ in range(n_interference):
            noise_brir, noise_info = self._load_brir(entries[rng.integers(len(entries))], fs)
            noise = self._generate_pink_noise(len(speech_audio), fs, rng)
            noise_images.append(self._apply_brir(noise, noise_brir))
            interferences.append({
                "noise_az": noise_info["azimuth"],
                "noise_dist": noise_info["distance"],
                "angular_separation": self._angular_separation(noise_info["azimuth"], speech_az),
            })

        # BRIR lengths can differ even within a room; preserve each full tail.
        max_length = max([speech_image.shape[-1]] + [image.shape[-1] for image in noise_images])
        speech_image = np.pad(speech_image, ((0, 0), (0, max_length - speech_image.shape[-1])))
        noise_images = [np.pad(image, ((0, 0), (0, max_length - image.shape[-1])))
                        for image in noise_images]

        # add signal to noise ratio
        if n_interference > 0:
            
            noise_images = np.stack(noise_images)

            snr_db = rng.uniform(-5, 20)

            noise_image = noise_images.sum(axis=0)

            p_speech = np.mean(speech_image**2)
            p_noise = np.mean(noise_image**2)

            # check room effects did not create silence
            if (
                not np.isfinite(p_speech)
                or not np.isfinite(p_noise)
                or p_speech < 1e-10
                or p_noise < 1e-10
            ):
                return None

            gain = np.sqrt(
                (p_speech / p_noise) * 10**(-snr_db / 10)
            )

            noise_images *= gain

            mixture = speech_image + noise_images.sum(axis=0)

        else:

            mixture = speech_image.copy()
            snr_db = np.inf

        metadata = {
            "hrir subject": subject,
            "speech transcript": Path(train_transcript).read_text(),
            "rt60": rt,
            "speech_azimuth": speech_az,
            "speech_distance": speech_dist,
            "interferences": interferences,
            "snr_db": snr_db,
        }
        return torch.as_tensor(mixture, dtype=torch.float32), torch.as_tensor(speech_image, dtype=torch.float32), metadata


def _collate_samples(batch):
    """Pad room responses to the longest example; retain variable metadata."""
    mixtures, targets, metadata = zip(*batch)
    lengths = torch.tensor([sample.shape[-1] for sample in mixtures])
    max_length = int(lengths.max())
    def pad(samples):
        return torch.stack([
            torch.nn.functional.pad(sample, (0, max_length - sample.shape[-1]))
            for sample in samples
        ])
    return pad(mixtures), pad(targets), lengths, list(metadata)


def _seed_worker(worker_id):
    worker = torch.utils.data.get_worker_info()
    worker.dataset.rng = np.random.default_rng(worker.seed) #type: ignore

    
def create_dataloader_from_config(dataset_config, rng, batch_size, num_workers=0, shuffle=True):
    
    speech_datasets = dataset_config.get("speech_datasets")
    if not speech_datasets or any(not config.get("path") for config in speech_datasets):
        raise ValueError("speech_datasets must contain entries with a path")
    for config in speech_datasets:
        if not _project_path(config["path"]).is_dir():
            raise ValueError(f"Speech directory does not exist: {config['path']}")

    validation_seed = dataset_config.get("validation_seed")
    if validation_seed is not None:
        shuffle = False

    brir_database = dataset_config.get("brir_database")
    if not brir_database:
        raise ValueError("dataset config must specify brir_database")

    dataset = SampleDataset(
        speech_datasets, brir_database, rng,
        validation_seed=validation_seed,
    )

    if not dataset:
        raise ValueError("No .wav files found in speech_datasets")

    loader_generator = torch.Generator()
    loader_seed = validation_seed if validation_seed is not None else int(rng.integers(0, 2**63))
    loader_generator.manual_seed(loader_seed)

    epoch_size = dataset_config.get("epoch_size")

    sampler = None
    if epoch_size is not None and validation_seed is None:
        if epoch_size <= 0:
            raise ValueError("epoch_size must be positive")

        sampler = torch.utils.data.RandomSampler(
            dataset,
            replacement=True,
            num_samples=epoch_size,
            generator=loader_generator,
        )

        return torch.utils.data.DataLoader(
            dataset, 
            batch_size=batch_size, 
            sampler=sampler,
            shuffle=shuffle if sampler is None else False,
            num_workers=num_workers,
            persistent_workers=num_workers > 0, 
            pin_memory=True,
            drop_last=dataset_config.get("drop_last", False), 
            collate_fn=_collate_samples,
            worker_init_fn=_seed_worker, 
            generator=loader_generator,
        )
    
    else:
        return torch.utils.data.DataLoader(
            dataset, 
            batch_size=batch_size, 
            shuffle=shuffle, 
            num_workers=num_workers,
            persistent_workers=num_workers > 0, 
            pin_memory=True,
            drop_last=dataset_config.get("drop_last", False), 
            collate_fn=_collate_samples,
            worker_init_fn=_seed_worker, 
            generator=loader_generator,
        )

class TestDataset(torch.utils.data.Dataset):

    def __init__(self,
                 speech_datasets,
                 param_config,
                 hrirs,
                 rng: np.random.Generator,
                 validation_seed=None,
                 include_noise=True,):
        
        self.validation_seed = validation_seed
        self.include_noise = include_noise

        self.hrirs = hrirs
        self.hrir_subject = param_config.get("hrir_subject")
        self.rng = rng
        
        self.rt60 = param_config.get("rt60")
        self.snr_ratio = param_config.get("snr_ratio")
        self.source_azimuth = param_config.get("source_azimuth")
        self.source_distance = param_config.get("source_distance")
        self.noise_azimuth = param_config.get("noise_azimuth")
        self.noise_distance = param_config.get("noise_distance")

        self.audio_filenames = []
        for config in speech_datasets:
            dir_path = config["path"]
            self.audio_filenames.extend(list(_project_path(dir_path).rglob("*.wav")))

        self.audio_filenames = sorted(self.audio_filenames)

    def _sample_source_position(self, receiver_position, azimuth, distance):

        theta = np.deg2rad(azimuth)

        direction = np.array([
            np.cos(theta),
            np.sin(theta),
            0.0
        ])

        position = receiver_position + distance * direction

        return position, azimuth, distance

    # return angular separation
    def _angular_separation(self, a, b):
        return abs((a - b + 180) % 360 - 180)

    def _generate_pink_noise(self, n_samples, fs, rng):

        # Generate white Gaussian noise
        white = rng.standard_normal(n_samples)

        # Transform to frequency domain
        spectrum = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n_samples, d=1/fs)

        # Construct pink noise spectral weighting
        weights = np.zeros_like(freqs)
        weights[1:] = 1 / np.sqrt(freqs[1:])

        # Shape the spectrum
        spectrum *= weights

        # Transform back to time domain
        pink = np.fft.irfft(spectrum, n=n_samples)

        # Normalize to unit RMS
        pink /= np.sqrt(np.mean(pink**2))

        return pink.astype(np.float32)

    def __len__(self):
        return len(self.audio_filenames)

    def __getitem__(self, idx):
        if self.validation_seed is None:
            item_rng = self.rng
        else:
            seed = np.random.SeedSequence([self.validation_seed, idx])
            item_rng = np.random.default_rng(seed)

        return self._getitem_impl(idx,item_rng)

    def _getitem_impl(self, idx, rng):
        for _ in range(16):
            sample = self._make_sample(idx,rng)

            if sample is not None:
                return sample

            idx = rng.integers(len(self))

        raise RuntimeError(
            "Could not produce a valid audio sample after 16 attempts"
        )

    def _make_sample(self,
                    idx,
                    rng,
                    ):

        subject = self.hrir_subject
        subject_data = self.hrirs[subject]
        dir_left, dir_right = subject_data["directivities"]

        train_voice = self.audio_filenames[idx]
        # TIMIT converted audio files are named like SA1.WAV.wav.
        transcript_name = train_voice.stem
        if transcript_name.lower().endswith('.wav'):
            transcript_name = Path(transcript_name).stem
        train_transcript = train_voice.with_name(transcript_name + '.TXT')
        if not train_transcript.exists():
            train_transcript = train_voice.with_name(transcript_name + '.txt')
        fs, speech_audio = wavfile.read(train_voice)
        
        assert fs == 16000, "Speech Audio Not 16kHz As Expected"
        if speech_audio.dtype != np.int16:
            raise ValueError(f"Expected 16-bit integer audio: {train_voice}")
        
        speech_audio = speech_audio.astype(np.float32) / 32768.0

        # reduce audio clip to 1 second long
        start = 0
        if len(speech_audio) >= fs:
            start = rng.integers(len(speech_audio) - fs + 1)
            speech_audio = speech_audio[start:start + fs]
        else:
            padding = [(0, fs - len(speech_audio))] + [(0, 0)] * (speech_audio.ndim - 1)
            speech_audio = np.pad(speech_audio, padding)

        # check speech clip is not silent
        speech_power = np.mean(speech_audio ** 2)
        if not np.isfinite(speech_power) or speech_power < 1e-10:
            return None

        # create rt generators
        rt = self.rt60
        n_interference = int(self.include_noise)

        # create room
        room = create_room(rt)

        # set receiver in center of room
        receiver = np.array(room.shoebox_dim) / 2.0

        speech_pos, speech_az, speech_dist = self._sample_source_position(receiver, self.source_azimuth, self.source_distance)

        noise_positions = [
            self._sample_source_position(receiver, self.noise_azimuth, self.noise_distance)
            for _ in range(n_interference)
        ]

        #add speech and noise sources to room
        room.add_source(
            speech_pos,
            signal=speech_audio
        )

        interferences = []
        for noise_pos, noise_az, noise_dist in noise_positions:
            noise = self._generate_pink_noise(
                len(speech_audio),
                fs,
                rng
            )

            room.add_source(
                noise_pos,
                signal=noise
            )

            interferences.append({
                "noise_az": noise_az,
                "noise_dist": noise_dist,
                "angular_separation":self._angular_separation(noise_az,speech_az)
            })
        
        # add receiver
        room.add_microphone(
            receiver,
            directivity=dir_left
        )

        room.add_microphone(
            receiver,
            directivity=dir_right
        )
        
        # generate samples
        room.compute_rir()
        premix = room.simulate(return_premix=True)
        
        if premix is None or premix.ndim != 3 or premix.shape[0] < 1:
            raise ValueError("Room simulation did not return the expected source signals")

        speech_image = premix[0] 

        # add signal to noise ratio
        if n_interference > 0:
            
            noise_images = premix[1:]

            snr_db = self.snr_ratio

            noise_image = noise_images.sum(axis=0)

            p_speech = np.mean(speech_image**2)
            p_noise = np.mean(noise_image**2)

            # check room effects did not create silence
            if (
                not np.isfinite(p_speech)
                or not np.isfinite(p_noise)
                or p_speech < 1e-10
                or p_noise < 1e-10
            ):
                return None

            gain = np.sqrt(
                (p_speech / p_noise) * 10**(-snr_db / 10)
            )

            noise_images *= gain

            mixture = speech_image + noise_images.sum(axis=0)

        else:

            mixture = speech_image.copy()
            snr_db = np.inf

        metadata = {
            "hrir subject": subject,
            "speech transcript": Path(train_transcript).read_text(),
            "speech_file": str(train_voice),
            "speech_start_sample": int(start),
            "rt60": rt,
            "speech_azimuth": speech_az,
            "speech_distance": speech_dist,
            "interferences": interferences,
            "snr_db": snr_db,
        }
        return torch.as_tensor(mixture, dtype=torch.float32), torch.as_tensor(speech_image, dtype=torch.float32), metadata
