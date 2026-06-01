#!/usr/bin/env python3
"""
Utility functions for production deployment
Handles file operations, validation, and error handling
"""
import os
import hashlib
import json
import torch
from datetime import datetime
from typing import Dict, Any, Optional


def ensure_directory(path: str) -> None:
    """
    Ensure directory exists, create if it doesn't

    Args:
        path: Directory path to create
    """
    os.makedirs(path, exist_ok=True)


def get_model_checksum(filepath: str) -> str:
    """
    Calculate SHA256 checksum of model file

    Args:
        filepath: Path to model file

    Returns:
        Hexadecimal checksum string
    """
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        # Read in 64kb chunks
        for byte_block in iter(lambda: f.read(65536), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def save_checksum(filepath: str, checksum: str) -> None:
    """
    Save checksum to file

    Args:
        filepath: Model filepath
        checksum: SHA256 checksum
    """
    checksum_file = f"{filepath}.sha256"
    with open(checksum_file, 'w') as f:
        f.write(f"{checksum}  {os.path.basename(filepath)}\n")


def validate_checksum(filepath: str) -> bool:
    """
    Validate model file against stored checksum

    Args:
        filepath: Path to model file

    Returns:
        True if valid, False otherwise
    """
    checksum_file = f"{filepath}.sha256"

    if not os.path.exists(checksum_file):
        print(f"[WARNING] No checksum file found for {filepath}")
        return False

    # Read stored checksum
    with open(checksum_file, 'r') as f:
        stored_checksum = f.read().strip().split()[0]

    # Calculate current checksum
    current_checksum = get_model_checksum(filepath)

    if stored_checksum != current_checksum:
        print(f"[ERROR] Checksum mismatch for {filepath}")
        print(f"  Expected: {stored_checksum}")
        print(f"  Got:      {current_checksum}")
        return False

    return True


def load_model_safe(filepath: str, map_location: str = 'cpu', validate: bool = True) -> Dict[str, Any]:
    """
    Safely load PyTorch model with validation

    Args:
        filepath: Path to model file
        map_location: Device to load model to
        validate: Whether to validate checksum

    Returns:
        Model checkpoint dictionary

    Raises:
        FileNotFoundError: If model file doesn't exist
        ValueError: If checksum validation fails
        RuntimeError: If model loading fails
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found: {filepath}")

    # Validate checksum if requested
    if validate and not validate_checksum(filepath):
        raise ValueError(f"Model checksum validation failed: {filepath}")

    # Load with security: weights_only=True
    # For models containing numpy arrays, we need to allow numpy reconstruction
    try:
        import numpy
        # Allow numpy types for weights_only loading (PyTorch 2.6+)
        with torch.serialization.safe_globals([numpy.core.multiarray._reconstruct, numpy.ndarray]):
            checkpoint = torch.load(filepath, map_location=map_location, weights_only=True)
    except (AttributeError, Exception) as e:
        # Fallback for older PyTorch or if safe_globals not available
        try:
            checkpoint = torch.load(filepath, map_location=map_location, weights_only=True)
        except Exception:
            print(f"[WARNING] Loading with weights_only=True failed")
            print(f"[WARNING] Falling back to legacy mode (SECURITY RISK - use only with trusted models)")
            checkpoint = torch.load(filepath, map_location=map_location, weights_only=False)

    # Validate checkpoint structure
    required_keys = ['policy_net']
    missing_keys = [key for key in required_keys if key not in checkpoint]

    if missing_keys:
        raise RuntimeError(f"Invalid checkpoint: missing keys {missing_keys}")

    return checkpoint


def save_model_with_metadata(
    filepath: str,
    model_dict: Dict[str, Any],
    metadata: Optional[Dict[str, Any]] = None,
    create_checksum: bool = True
) -> None:
    """
    Save model with metadata and optional checksum

    Args:
        filepath: Path to save model
        model_dict: Model state dictionary
        metadata: Additional metadata to save
        create_checksum: Whether to create checksum file
    """
    # Ensure directory exists
    ensure_directory(os.path.dirname(filepath))

    # Add metadata if provided
    if metadata:
        model_dict['metadata'] = {
            **metadata,
            'saved_at': datetime.now().isoformat(),
            'pytorch_version': torch.__version__
        }

    # Save model
    torch.save(model_dict, filepath)

    # Create checksum
    if create_checksum:
        checksum = get_model_checksum(filepath)
        save_checksum(filepath, checksum)
        print(f"[OK] Model saved with checksum: {filepath}")
    else:
        print(f"[OK] Model saved: {filepath}")


def validate_state_dimension(checkpoint: Dict[str, Any], expected_dim: int) -> bool:
    """
    Validate that model's state dimension matches expected

    Args:
        checkpoint: Model checkpoint dictionary
        expected_dim: Expected state dimension

    Returns:
        True if dimensions match

    Raises:
        ValueError: If dimensions don't match
    """
    if 'policy_net' not in checkpoint:
        raise ValueError("Invalid checkpoint: 'policy_net' not found")

    # Get first layer to determine state dimension
    first_layer_key = 'feature_layer.0.weight'

    if first_layer_key not in checkpoint['policy_net']:
        print(f"[WARNING] Could not find {first_layer_key} in checkpoint")
        return True  # Skip validation

    first_layer = checkpoint['policy_net'][first_layer_key]
    model_state_dim = first_layer.shape[1]

    if model_state_dim != expected_dim:
        raise ValueError(
            f"State dimension mismatch: model has {model_state_dim}, "
            f"expected {expected_dim}"
        )

    return True


def create_inference_only_checkpoint(
    source_path: str,
    dest_path: str,
    include_target: bool = False
) -> None:
    """
    Create inference-only checkpoint (remove training components)

    Args:
        source_path: Source model path
        dest_path: Destination path for inference model
        include_target: Whether to include target network
    """
    # Load source checkpoint
    checkpoint = load_model_safe(source_path, validate=False)

    # Create inference-only checkpoint
    inference_checkpoint = {
        'policy_net': checkpoint['policy_net'],
    }

    if include_target and 'target_net' in checkpoint:
        inference_checkpoint['target_net'] = checkpoint['target_net']

    # Add metadata
    metadata = {
        'model_type': 'inference_only',
        'source_model': source_path,
        'training_steps': checkpoint.get('training_step', 'unknown'),
        'epsilon': checkpoint.get('epsilon', 0.0)
    }

    # Save inference model
    save_model_with_metadata(dest_path, inference_checkpoint, metadata)

    # Calculate size reduction
    source_size = os.path.getsize(source_path) / (1024 * 1024)
    dest_size = os.path.getsize(dest_path) / (1024 * 1024)
    reduction = ((source_size - dest_size) / source_size) * 100

    print(f"[OK] Inference model created:")
    print(f"  Source: {source_size:.2f} MB")
    print(f"  Inference: {dest_size:.2f} MB")
    print(f"  Reduction: {reduction:.1f}%")


if __name__ == "__main__":
    print("Utility Functions for Production Deployment")
    print("=" * 70)
    print()
    print("Available functions:")
    print("  - ensure_directory(path)")
    print("  - get_model_checksum(filepath)")
    print("  - validate_checksum(filepath)")
    print("  - load_model_safe(filepath)")
    print("  - save_model_with_metadata(filepath, model_dict, metadata)")
    print("  - validate_state_dimension(checkpoint, expected_dim)")
    print("  - create_inference_only_checkpoint(source, dest)")
