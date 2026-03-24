import os
import random

import numpy as np


def set_global_seed(seed):
    if seed is None:
        return None

    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch as th
    except ImportError:
        return seed

    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed(seed)
        th.cuda.manual_seed_all(seed)

    if hasattr(th.backends, "cudnn"):
        th.backends.cudnn.deterministic = True
        th.backends.cudnn.benchmark = False

    try:
        th.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass

    return seed
