import json
import copy
import numpy as np
from typing import Dict, Any

def posterior_shaping(json_file_path: str, alpha: float = 0.1) -> Dict[str, Any]:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("Argument 'alpha' must be between 0.0 and 1.0.")

    try:
        with open(json_file_path, 'r') as f:
            original_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: The file was not found at {json_file_path}")
        return None
    except json.JSONDecodeError:
        print(f"Error: The file at {json_file_path} is not a valid JSON file.")
        return None

    if "sample_results" not in original_data or not isinstance(original_data["sample_results"], list):
        print("Error: JSON file must contain a 'sample_results' key with a list of samples.")
        return None

    modified_data = copy.deepcopy(original_data)

    processed_count = 0
    for sample in modified_data["sample_results"]:
        if "probabilities" in sample:
            original_probs = np.array(sample["probabilities"])

            n_classes = len(original_probs)
            if n_classes == 0:
                continue

            uniform_dist_val = alpha / n_classes
            shaped_probs = (1 - alpha) * original_probs + uniform_dist_val

            sample["probabilities"] = shaped_probs.tolist()
            processed_count += 1

    return modified_data

def onehot_shaping(json_file_path: str) -> Dict[str, Any]:

    try:
        with open(json_file_path, 'r') as f:
            original_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: The file was not found at {json_file_path}")
        return None
    except json.JSONDecodeError:
        print(f"Error: The file at {json_file_path} is not a valid JSON file.")
        return None

    if "sample_results" not in original_data or not isinstance(original_data["sample_results"], list):
        print("Error: JSON file must contain a 'sample_results' key with a list of samples.")
        return None

    modified_data = copy.deepcopy(original_data)

    processed_count = 0
    for sample in modified_data["sample_results"]:
        if "probabilities" in sample:
            original_probs = np.array(sample["probabilities"])

            n_classes = len(original_probs)
            if n_classes == 0:
                continue

            onehot_vector = np.zeros(n_classes, dtype=float)

            if len(original_probs) > 0:
                max_index = np.argmax(original_probs)
                onehot_vector[max_index] = 1.0

            sample["probabilities"] = onehot_vector.tolist()
            processed_count += 1

    return modified_data

def posterior_shaping_from_dict(data: Dict[str, Any], alpha: float = 0.1) -> Dict[str, Any]:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("Argument 'alpha' must be between 0.0 and 1.0.")

    if not isinstance(data, dict) or "sample_results" not in data or not isinstance(data["sample_results"], list):
        print("Error: Input 'data' must be a dictionary containing a 'sample_results' key with a list.")
        return None

    modified_data = copy.deepcopy(data)

    processed_count = 0
    for sample in modified_data["sample_results"]:
        if "probabilities" in sample:
            original_probs = np.array(sample["probabilities"])
            n_classes = len(original_probs)
            if n_classes == 0:
                continue

            uniform_dist_val = alpha / n_classes
            shaped_probs = (1 - alpha) * original_probs + uniform_dist_val

            sample["probabilities"] = shaped_probs.tolist()
            processed_count += 1

    return modified_data

def onehot_shaping_from_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(data, dict) or "sample_results" not in data or not isinstance(data["sample_results"], list):
        print("Error: Input 'data' must be a dictionary containing a 'sample_results' key with a list.")
        return None

    modified_data = copy.deepcopy(data)

    processed_count = 0
    for sample in modified_data["sample_results"]:
        if "probabilities" in sample:
            original_probs = np.array(sample["probabilities"])
            n_classes = len(original_probs)
            if n_classes == 0:
                continue

            onehot_vector = np.zeros(n_classes, dtype=float)

            if len(original_probs) > 0:
                max_index = np.argmax(original_probs)
                onehot_vector[max_index] = 1.0

            sample["probabilities"] = onehot_vector.tolist()
            processed_count += 1

    return modified_data