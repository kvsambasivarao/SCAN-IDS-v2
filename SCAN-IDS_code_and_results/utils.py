"""Utility functions used by the SCAN-IDS generator."""
import numpy as np
from config import ECU_BLOCKS


def seed_everything(seed: int):
    return np.random.default_rng(seed)


def ecu_of(can_id: int) -> str:
    return next(name for top, name in ECU_BLOCKS if can_id <= top)


def format_can_id(can_id: int) -> str:
    return f"0x{can_id:03X}"
