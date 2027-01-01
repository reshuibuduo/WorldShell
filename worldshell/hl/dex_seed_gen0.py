#!/usr/bin/env python3
"""dex_seed_gen0.py - Zero-Knowledge Generic Gen-0 Seed Controller for WorldShell-HL Dexterous Suite.

Contains ZERO task-specific logic, ZERO pre-scripted phases, and ZERO hand-tuned joint angles.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple
import numpy as np


def step_controller(obs: Dict[str, Any], state: Dict[str, Any]) -> Tuple[np.ndarray, bool]:
    """Hold the initial measured joint posture with camera off."""
    if "q_init" not in state:
        state["q_init"] = np.asarray(obs["joint_pos"], dtype=np.float64).copy()
    return state["q_init"].copy(), False
