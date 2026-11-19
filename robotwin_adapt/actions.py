"""16-D dual-arm EEF contract; rotations xyzw, translation in world axes."""
import numpy as np
from scipy.spatial.transform import Rotation

def reorder_quaternions(value, source, target):
    """Convert native RoboTwin wxyz to internal xyzw, or the inverse."""
    if source not in ('xyzw', 'wxyz') or target not in ('xyzw', 'wxyz'):
        raise ValueError('Unknown quaternion convention')
    output = validate_eef(value).copy()
    if source != target:
        for start in (3, 11):
            order = [1, 2, 3, 0] if source == 'wxyz' else [3, 0, 1, 2]
            output[..., start:start+4] = output[..., [start+i for i in order]]
    return output.astype(np.float32)

def validate_eef(value):
    value = np.asarray(value, dtype=np.float64)
    if value.shape[-1] != 16 or not np.isfinite(value).all():
        raise ValueError('Expected finite [...,16] EEF array')
    for offset in (0, 8):
        if np.any(np.linalg.norm(value[..., offset+3:offset+7], axis=-1) < 1e-8):
            raise ValueError('Zero quaternion')
    return value

def encode_relative(absolute_targets, anchor):
    target = validate_eef(absolute_targets)
    anchor = validate_eef(anchor)
    if anchor.shape != (16,):
        raise ValueError('Anchor must be one current 16-D robot state')
    output = target.copy()
    for start in (0, 8):
        output[..., start:start+3] -= anchor[start:start+3]
        rotation = Rotation.from_quat(anchor[start+3:start+7]).inv() * Rotation.from_quat(target[..., start+3:start+7].reshape(-1, 4))
        quat = rotation.as_quat().reshape(target[..., start+3:start+7].shape)
        output[..., start+3:start+7] = quat * np.where(quat[..., -1:] < 0, -1, 1)
    return output.astype(np.float32)

def encode_relative_windows(absolute_targets, anchors):
    """Encode [windows,horizon,16] using one current anchor per window."""
    target = validate_eef(absolute_targets)
    anchors = validate_eef(anchors)
    if target.ndim != 3 or anchors.shape != (target.shape[0], 16) or target.shape[1] < 1:
        raise ValueError('Expected targets [W,H,16] and anchors [W,16]')
    output = target.copy()
    for start in (0, 8):
        output[..., start:start+3] -= anchors[:, None, start:start+3]
        shape = target[..., start+3:start+7].shape
        anchor_quat = np.broadcast_to(anchors[:, None, start+3:start+7], shape).reshape(-1, 4).copy()
        rotation = Rotation.from_quat(anchor_quat).inv() * Rotation.from_quat(target[..., start+3:start+7].reshape(-1, 4))
        quat = rotation.as_quat().reshape(shape)
        output[..., start+3:start+7] = quat * np.where(quat[..., -1:] < 0, -1, 1)
    return output.astype(np.float32)

def decode_relative(relative_targets, anchor):
    target = validate_eef(relative_targets)
    anchor = validate_eef(anchor)
    if anchor.shape != (16,):
        raise ValueError('Anchor must be one current 16-D robot state')
    output = target.copy()
    for start in (0, 8):
        output[..., start:start+3] += anchor[start:start+3]
        rotation = Rotation.from_quat(anchor[start+3:start+7]) * Rotation.from_quat(target[..., start+3:start+7].reshape(-1, 4))
        output[..., start+3:start+7] = rotation.as_quat().reshape(target[..., start+3:start+7].shape)
    return output.astype(np.float32)

def normalize(value, statistics):
    return ((np.asarray(value) - np.asarray(statistics['mean'])) / np.asarray(statistics['std'])).astype(np.float32)

def denormalize(value, statistics):
    return np.asarray(value) * np.asarray(statistics['std']) + np.asarray(statistics['mean'])
