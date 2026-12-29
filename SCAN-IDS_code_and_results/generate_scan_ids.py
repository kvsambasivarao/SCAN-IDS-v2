"""Generate the SCAN-IDS simulated CAN dataset (Algorithm 1)."""
import argparse
import csv
from pathlib import Path

import numpy as np

from config import *
from utils import seed_everything, ecu_of, format_can_id


def walk(rng, n, start, step, lo, hi):
    out, v = np.empty(n, int), float(start)
    for i, d in enumerate(rng.normal(0, step, n)):
        v = v + d
        v = 2 * lo - v if v < lo else 2 * hi - v if v > hi else v
        out[i] = int(round(min(max(v, lo), hi)))
    return out


def normal_payloads(rng, cid, n):
    """Byte-aligned signals: physical values drift slowly; byte 7 is a rolling counter."""
    p = np.zeros((n, 8), int)
    if cid == 0x0C0:                                   # engine speed, coolant, load
        raw = walk(rng, n, 2000, 12, 700, 6000) * RPM_SCALE
        p[:, 0], p[:, 1] = raw >> 8, raw & 255
        p[:, 2] = walk(rng, n, 130, 0.05, 110, 150)
        p[:, 3] = walk(rng, n, 60, 0.8, 0, 200)
    elif cid == 0x1A0:                                 # gear 0-6, shaft speed
        p[:, 0] = walk(rng, n, 3, 0.04, 0, 6)
        shaft = walk(rng, n, 1500, 15, 0, 6000)
        p[:, 1], p[:, 2] = shaft >> 8, shaft & 255
    elif cid == 0x2B0:                                 # brake pressure, zero when released
        p[:, 0] = np.clip(walk(rng, n, 0, 3, -60, 200), 0, 200)
        p[:, 1] = (p[:, 0] > 0).astype(int)
    elif cid == 0x3D0:                                 # steering angle, 0.1 deg, offset 32768
        raw = walk(rng, n, 32768, 8, 32768 - 4500, 32768 + 4500)
        p[:, 0], p[:, 1] = raw >> 8, raw & 255
    elif cid == 0x6C4:                                 # vehicle speed, four wheel speeds
        v = walk(rng, n, 50, 0.25, 0, 180)
        p[:, 0] = v
        for j in range(1, 5):
            p[:, j] = np.clip(v + rng.integers(-1, 2, n), 0, 255)
    else:                                              # other messages
        for j in range(4):
            p[:, j] = walk(rng, n, rng.integers(40, 200), 0.2 * (j + 1), 0, 255)
        p[:, 4] = rng.integers(0, 4)
    p[:, 7] = np.arange(n) % 16
    return p


def normal_traffic(rng):
    total = FRAME_COUNTS["Normal"]
    weight = {c: 1.0 / per for c, per in NORMAL_PERIODS.items()}
    counts = {c: int(total * w / sum(weight.values())) for c, w in weight.items()}
    counts[min(counts)] += total - sum(counts.values())
    rows, by_id = [], {}
    for cid, n in counts.items():
        period = NORMAL_DURATION_S / n
        t = rng.uniform(0, period) + period * np.arange(n) + rng.normal(0, 0.02 * period, n)
        t = np.sort(np.clip(t, 0, None))
        pay = normal_payloads(rng, cid, n)
        by_id[cid] = (t, pay)
        rows += [(float(a), cid, 8, b.tolist(), "Normal") for a, b in zip(t, pay)]
    return rows, by_id


def episodes(rng, label):
    """Yield (episode number, frame times) for one attack category."""
    n = FRAME_COUNTS[label]
    lo, hi = INTERVAL[label]
    for k in range(EPISODES):
        m = n // EPISODES + (k < n % EPISODES)
        gaps = rng.uniform(lo, hi, m)
        start = rng.uniform(1.0, NORMAL_DURATION_S - gaps.sum() - 1.0)
        yield k, start + np.cumsum(gaps)


def inject(rng, normal, by_id):
    rows = []
    for k_label, label in enumerate(ATTACK_CLASSES[1:]):
        if label == "Replay Attack":
            picks = rng.choice(len(normal), FRAME_COUNTS[label], replace=False)
            delays = rng.uniform(*REPLAY_DELAY_S, FRAME_COUNTS[label])
            rows += [(normal[i][0] + d, normal[i][1], 8, list(normal[i][3]), label)
                     for i, d in zip(picks, delays)]
            continue
        for _, times in episodes(rng, label):
            rpm = int(rng.integers(0, 8001)) * RPM_SCALE
            gear = int(rng.integers(7, 256))
            brake = int(rng.choice([0x00, 0xFF]))
            sign = int(rng.choice([-1, 1]))
            for t in times:
                t = float(t)
                if label == "DoS Attack":
                    rows.append((t, 0x000, 8, [0] * 8, label))
                elif label == "Fuzzy Attack":
                    dlc = int(rng.integers(0, 9))
                    rows.append((t, int(rng.integers(0, 0x800)), dlc,
                                 rng.integers(0, 256, dlc).tolist(), label))
                elif label == "Sensor Flooding":
                    rows.append((t, int(rng.integers(0x400, 0x500)), 8,
                                 rng.integers(0, 256, 8).tolist(), label))
                else:
                    cid = SPOOF_TARGET[label]
                    nt, pay = by_id[cid]
                    p = pay[max(np.searchsorted(nt, t) - 1, 0)].tolist()   # last real frame
                    if label == "RPM Spoofing":
                        p[0], p[1] = rpm >> 8, rpm & 255
                    elif label == "Gear Spoofing":
                        p[0] = gear
                    elif label == "Brake Spoofing":
                        p[0] = brake
                    elif label == "Steering Spoofing":
                        raw = ((p[0] << 8) | p[1]) + sign * STEERING_OFFSET_RAW
                        p[0], p[1] = raw >> 8, raw & 255
                    elif label == "Speed Spoofing":
                        p[0] = min(p[0] + SPEED_OFFSET_KMH, 255)
                    rows.append((t, cid, 8, p, label))
    return rows


FIELDS = ["Timestamp_us", "CAN_ID", "ECU", "DLC"] + [f"DATA{i}" for i in range(8)] + [
    "Binary_Label", "Flag", "Severity"]


def generate(output, seed=SEED):
    rng = seed_everything(seed)
    normal, by_id = normal_traffic(rng)
    rows = sorted(normal + inject(rng, normal, by_id), key=lambda r: r[0])   # time order
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for t, cid, dlc, p, label in rows:
            w.writerow([int(round(t * 1e6)), format_can_id(cid), ecu_of(cid), dlc]
                       + list(p) + [""] * (8 - dlc)
                       + [int(label != "Normal"), label, SEVERITY_MAP[label]])
    return output


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="data/scan_ids.csv")
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    generate(a.output, a.seed)
