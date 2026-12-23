#!/usr/bin/env python
"""
2 s windows + features, with a 70/30 train/test split by USER (no user in both sets).

Datasets (one class label each):
    ecg_1   ECG        12-lead Arrhythmia (first 100 records, every lead)   user = record (patient)
    eeg_1   EEG        AEP EEG ex05-07, 4 channels                           user = subject s01..s20
    bmov_1  Body sway  Body Sway WOL2 (Mx, My, CoPx, CoPy)                   user = subject S1..S28
    nbio_1  Non-bio    GTZAN resampled to 1 kHz                              user = clip
    nbio_2  Non-bio    Questset VR traffic (bytes per 1 ms), 16 windows/session   user = participant

For each dataset:  raw data -> non-overlapping 2 s windows (1 s trimmed at start and end; GTZAN start only)
                   -> users split 70/30 at random (SEED)
                   -> Gaussian noise at 20 dB SNR (relative to each window) on a random half of the
                      TRAINING windows; test windows stay clean
                   -> 12 features per window
Features: fuzzEn1-fuzzEn10 (EntropyHub FuzzEn, m=10, tau=1, r=(0.2, 2)), psd_mean, psd_std (Welch, 0-40 Hz).

Output (in the folder of this script):
    windows/<name>.csv             one 2 s window per row
    windows/<name>_index.csv       record, channel, start_sample, user, split (train/test), noisy of each window
    windows/registry.csv           class, label, fs, window and user counts of every dataset
    features/<name>_features.csv   12 features + label + record, channel, start_sample, user, split
    features/train_features.csv    all datasets, split == train (70% of users)
    features/test_features.csv     all datasets, split == test  (30% of users)

Usage:
    python extract_features.py                 # all datasets, 48 workers
    python extract_features.py ecg_1 eeg_1     # only these
    python extract_features.py --combine       # only rebuild registry + train/test files
"""
import os

# one thread per worker process, so N workers use N cores (set before numpy is imported)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import glob
import re
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import wfdb
import librosa
import EntropyHub as EH
from scipy.signal import welch

# ---------------------------------------------------------------- configuration
BASE     = os.path.dirname(os.path.abspath(__file__))
RAW      = os.path.join(BASE, "RawDataset", "Dataset")   # raw datasets
OUT      = BASE
WIN_DIR  = os.path.join(OUT, "windows")
FEAT_DIR = os.path.join(OUT, "features")

WIN_SEC    = 2         # window length in seconds (non-overlapping)
N_JOBS     = 48        # worker processes for feature extraction
SEED       = 42        # user split
TRAIN_FRAC = 0.7       # share of users in the training set
NOISE_SNR_DB = 20      # Gaussian noise on half of the training windows, relative to each window's std

LABELS = {"ecg": 0, "eeg": 1, "bmov": 2, "nbio": 3}

# Feature settings
PSD_BAND = (0, 40)
FUZZ_M, FUZZ_TAU, FUZZ_R = 10, 1, (0.2, 2)

# ---------------------------------------------------------------- raw-data loaders
# Each loader yields (record, channel, 1-D signal) at the dataset's native rate.
P = {
    "arrhythmia": os.path.join(RAW, "a-large-scale-12-lead-electrocardiogram-database-for-arrhythmia-study-1.0.0 (1)",
                               "a-large-scale-12-lead-electrocardiogram-database-for-arrhythmia-study-1.0.0", "WFDBRecords"),
    "eeg":        os.path.join(RAW, "auditory-evoked-potential-eeg-biometric-dataset-1.0.0", "Raw_Data"),
    "bmov":       os.path.join(RAW, "body-sway-when-standing-and-listening-to-music",
                               "body-sway-when-standing-and-listening-to-music-modified-to-reinforce-virtual-reality-environment-motion-1.0.0"),
    "gtzan":      os.path.join(RAW, "gtzan"),
    "questset":   os.path.join(RAW, "questset", "Questset", "Complete data"),
}


def load_arrhythmia(max_records=100):
    # 10 s, 12-lead records; every lead is its own signal
    n = 0
    for hea in sorted(glob.glob(os.path.join(P["arrhythmia"], "*", "*", "*.hea"))):
        if n >= max_records:
            break
        rec = hea[:-4]
        try:
            r = wfdb.rdrecord(rec)
        except Exception as e:
            print("   skip", os.path.basename(rec), e); continue
        n += 1
        for ch, name in enumerate(r.sig_name):
            yield os.path.basename(rec), name, r.p_signal[:, ch]


EEG_COLS = [" EXG Channel 0", " EXG Channel 1", " EXG Channel 2", " EXG Channel 3"]


def load_eeg(experiments=("ex05", "ex06", "ex07")):
    # files sXX_exYY.txt; 4 EEG channels, other columns (accelerometer, timestamps) ignored
    for f in sorted(os.listdir(P["eeg"])):
        m = re.fullmatch(r"(s\d\d)_(ex\d\d)\.txt", f)
        if not m or m.group(2) not in experiments:
            continue
        df = pd.read_csv(os.path.join(P["eeg"], f), usecols=EEG_COLS)
        for i, c in enumerate(EEG_COLS):
            yield f[:-4], f"EXG{i}", df[c].to_numpy(float)


def load_bmov(trial="WOL2", chans=("Mx", "My", "CoPx", "CoPy")):
    subjects = sorted(glob.glob(os.path.join(P["bmov"], "S[0-9]*")), key=lambda p: int(os.path.basename(p)[1:]))
    for s in subjects:
        f = os.path.join(s, trial + ".csv")
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f, usecols=list(chans))
        for c in chans:
            yield os.path.basename(s), c, df[c].to_numpy(float)


def load_gtzan(fs_out=1000):
    for wav in sorted(glob.glob(os.path.join(P["gtzan"], "*", "*.wav"))):
        try:
            x, _ = librosa.load(wav, sr=fs_out, mono=True)
        except Exception as e:
            print("   skip", os.path.basename(wav), e); continue
        yield os.path.basename(wav)[:-4], "mono", x.astype(np.float64)


def load_vrtraffic(fs=1000):
    # packet log (time, size) -> total bytes per 1 ms bin
    for f in sorted(glob.glob(os.path.join(P["questset"], "*", "*_traffic.csv"))):
        df = pd.read_csv(f, usecols=["time", "size"])
        t = df["time"].to_numpy()
        idx = np.floor((t - t.min()) * fs).astype(np.int64)
        yield os.path.basename(f)[:-4], "bytes", np.bincount(idx, weights=df["size"].to_numpy()).astype(float)


# user of each window (from its record name)
USER = {
    "record":      lambda rec: rec,                                                  # Arrhythmia patient, body sway subject, GTZAN clip
    "subject":     lambda rec: rec.str[:3],                                          # EEG s01..s20
    "participant": lambda rec: rec.str.replace(r"_(fast|slow)_traffic$", "", regex=True),   # VR participant
}

# ---------------------------------------------------------------- dataset table
# skip_sec: seconds dropped at the start and end (skip_end_sec overrides the end)
# max_per_signal: windows per channel (evenly spaced)
DATASETS = [
    dict(name="ecg_1",  cls="ecg",  fs=500,  loader=load_arrhythmia, user="record",
         source="12-lead Arrhythmia (first 100 records)",   skip_sec=1, max_per_signal=None),
    dict(name="eeg_1",  cls="eeg",  fs=200,  loader=load_eeg,        user="subject",
         source="AEP EEG in-ear (ex05-07)",                 skip_sec=1, max_per_signal=None),
    dict(name="bmov_1", cls="bmov", fs=1000, loader=load_bmov,       user="record",
         source="Body Sway WOL2 (Mx, My, CoPx, CoPy)",      skip_sec=1, max_per_signal=None),
    dict(name="nbio_1", cls="nbio", fs=1000, loader=load_gtzan,      user="record",
         source="GTZAN resampled to 1 kHz",                 skip_sec=1, skip_end_sec=0, max_per_signal=None),
    dict(name="nbio_2", cls="nbio", fs=1000, loader=load_vrtraffic,  user="participant",
         source="Questset VR traffic (bytes/ms)",           skip_sec=1, max_per_signal=16),
]
BY_NAME = {d["name"]: d for d in DATASETS}


# ---------------------------------------------------------------- windows + user split
def segment(x, fs, skip_sec=1, max_per_signal=None, skip_end_sec=None):
    """Non-overlapping WIN_SEC windows after trimming skip_sec at the start and
    skip_end_sec (default: skip_sec) at the end.
    Returns (windows, start_samples); windows with NaN/inf or zero variance are dropped."""
    if skip_end_sec is None:
        skip_end_sec = skip_sec
    w, s, e = int(WIN_SEC * fs), int(skip_sec * fs), int(skip_end_sec * fs)
    x = np.asarray(x, dtype=float)[s:len(x) - e]
    n = len(x) // w
    if n == 0:
        return np.empty((0, w)), np.empty(0, dtype=int)
    starts = np.arange(n) * w
    if max_per_signal and n > max_per_signal:
        starts = starts[np.linspace(0, n - 1, max_per_signal).round().astype(int)]
    W = np.stack([x[a:a + w] for a in starts])
    ok = np.isfinite(W).all(axis=1) & (W.std(axis=1) > 0)
    return W[ok], starts[ok] + s


def build_windows(ds, overwrite=False):
    out = os.path.join(WIN_DIR, f"{ds['name']}.csv")
    idx_out = out.replace(".csv", "_index.csv")
    if os.path.exists(out) and os.path.exists(idx_out) and not overwrite:
        print(f"skip  windows {ds['name']} (exists)", flush=True)
        return
    t = time.time()
    rows, meta = [], []
    for rec, ch, x in ds["loader"]():
        W, starts = segment(x, ds["fs"], ds.get("skip_sec", 1), ds.get("max_per_signal"), ds.get("skip_end_sec"))
        if len(W):
            rows.append(W.astype(np.float32))
            meta += [(rec, ch, int(a)) for a in starts]
    X = np.vstack(rows)
    idx = pd.DataFrame(meta, columns=["record", "channel", "start_sample"])

    # 70/30 split of the USERS (not windows): every window of a user goes to the same side
    idx["user"] = USER[ds["user"]](idx["record"])
    users = np.array(sorted(idx["user"].unique()))
    users = users[np.random.default_rng(SEED).permutation(len(users))]
    train_users = set(users[:int(round(TRAIN_FRAC * len(users)))])
    idx["split"] = np.where(idx["user"].isin(train_users), "train", "test")

    # noise on a random half of the TRAINING windows only (test stays clean), relative to each window:
    # noise std = window std / 10^(SNR/20), i.e. 10% of the signal std at 20 dB
    rng = np.random.default_rng(SEED + 1)
    tr = np.flatnonzero(idx["split"].to_numpy() == "train")
    noisy = np.sort(rng.choice(tr, size=len(tr) // 2, replace=False))
    sd = X[noisy].std(axis=1, keepdims=True) / 10 ** (NOISE_SNR_DB / 20)
    X[noisy] = (X[noisy] + rng.normal(0, 1, X[noisy].shape) * sd).astype(np.float32)
    idx["noisy"] = False
    idx.loc[noisy, "noisy"] = True

    pd.DataFrame(X).to_csv(out, index=False, float_format="%.7g")
    idx.to_csv(idx_out, index=False)
    print(f"done  windows {ds['name']}: {X.shape[0]} x {X.shape[1]} samples ({WIN_SEC} s @ {ds['fs']} Hz), "
          f"users {len(train_users)} train / {len(users) - len(train_users)} test, "
          f"windows train {len(tr)} ({len(noisy)} noisy) / test {len(idx) - len(tr)}, {time.time() - t:.0f}s",
          flush=True)


# ---------------------------------------------------------------- features
FEATURE_COLS = [f"fuzzEn{i}" for i in range(1, 11)] + ["psd_mean", "psd_std"]


def row_features(args):
    """12 features for one window: FuzzEn for m = 1..10 and mean/std of the 0-40 Hz Welch PSD."""
    x, fs = args
    x = np.asarray(x, dtype=float)
    fuzz = EH.FuzzEn(x, m=FUZZ_M, tau=FUZZ_TAU, r=FUZZ_R, Fx="default")[0]
    f, p = welch(x, fs=fs)
    band = p[(f >= PSD_BAND[0]) & (f <= PSD_BAND[1])]
    return list(fuzz) + [np.mean(band), np.std(band)]


def build_features(ds, jobs, overwrite=False):
    out = os.path.join(FEAT_DIR, f"{ds['name']}_features.csv")
    if os.path.exists(out) and not overwrite:
        print(f"skip  features {ds['name']} (exists)", flush=True)
        return
    t = time.time()
    X = pd.read_csv(os.path.join(WIN_DIR, f"{ds['name']}.csv")).to_numpy()
    idx = pd.read_csv(os.path.join(WIN_DIR, f"{ds['name']}_index.csv"))
    print(f"start features {ds['name']}: {len(X)} windows, {jobs} workers", flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        F = list(ex.map(row_features, [(x, ds["fs"]) for x in X], chunksize=4))
    df = pd.DataFrame(F, columns=FEATURE_COLS)
    df["label"] = LABELS[ds["cls"]]
    df = pd.concat([df, idx], axis=1)                            # keep record/user/split with each row
    df = df[np.isfinite(df[FEATURE_COLS]).all(axis=1)]          # drop windows with NaN/inf features
    df.to_csv(out, index=False)
    print(f"done  features {ds['name']}: {df.shape[0]} rows, {time.time() - t:.0f}s", flush=True)


# ---------------------------------------------------------------- registry + train/test files
def combine():
    reg, parts = [], []
    for ds in DATASETS:
        idx_f = os.path.join(WIN_DIR, f"{ds['name']}_index.csv")
        feat_f = os.path.join(FEAT_DIR, f"{ds['name']}_features.csv")
        if os.path.exists(idx_f):
            idx = pd.read_csv(idx_f)
            reg.append(dict(name=ds["name"], cls=ds["cls"], label=LABELS[ds["cls"]], source=ds["source"],
                            fs=ds["fs"], win_sec=WIN_SEC, win_samples=int(WIN_SEC * ds["fs"]),
                            n_windows=len(idx), n_users=idx["user"].nunique(),
                            train_users=idx.loc[idx.split == "train", "user"].nunique(),
                            test_users=idx.loc[idx.split == "test", "user"].nunique(),
                            file=f"{ds['name']}.csv"))
        if os.path.exists(feat_f):
            parts.append(pd.read_csv(feat_f).assign(source=ds["name"]))
    pd.DataFrame(reg).to_csv(os.path.join(WIN_DIR, "registry.csv"), index=False)
    if not parts:
        print("no feature files yet"); return
    all_df = pd.concat(parts, ignore_index=True)
    for split in ("train", "test"):
        d = all_df[all_df.split == split]
        d.to_csv(os.path.join(FEAT_DIR, f"{split}_features.csv"), index=False)
        print(split, d.shape, {int(k): int(v) for k, v in d["label"].value_counts().sort_index().items()}, flush=True)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", help="dataset names; none = every dataset")
    ap.add_argument("--jobs", type=int, default=N_JOBS, help=f"worker processes (default {N_JOBS})")
    ap.add_argument("--overwrite", action="store_true", help="rebuild files that already exist")
    ap.add_argument("--combine", action="store_true", help="only rebuild registry + train/test files")
    a = ap.parse_args()
    os.makedirs(WIN_DIR, exist_ok=True)
    os.makedirs(FEAT_DIR, exist_ok=True)
    if not a.combine:
        names = a.datasets or [d["name"] for d in DATASETS]
        bad = [n for n in names if n not in BY_NAME]
        if bad:
            ap.error(f"unknown dataset names {bad}; choose from {list(BY_NAME)}")
        t = time.time()
        for n in names:
            build_windows(BY_NAME[n], a.overwrite)
            build_features(BY_NAME[n], a.jobs, a.overwrite)
        print(f"total {time.time() - t:.0f}s", flush=True)
    combine()


if __name__ == "__main__":
    main()
