import os
import random
import numpy as np
import torch

def set_seed(seed: int, deterministic: bool = True):
    """
    Set seed for reproducibility in machine learning experiments.
    
    Args:
        seed (int): The seed value to be used for random number generators.
        deterministic (bool): Whether to enable deterministic behavior for reproducibility.
                              Note that enabling this may affect performance.
    """

    random.seed(seed)


    np.random.seed(seed)


    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


    os.environ["PYTHONHASHSEED"] = str(seed)

    print(f"Seed set to {seed}. Deterministic mode is {'enabled' if deterministic else 'disabled'}.")
