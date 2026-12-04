"""Convert checkpoint body orientations to OSC control-site orientations."""
import numpy as np
from scipy.spatial.transform import Rotation


def body_target_to_site_rotvec(target_quaternion, body_matrix, site_matrix):
    body_to_site = np.asarray(body_matrix).reshape(3, 3).T @ np.asarray(site_matrix).reshape(3, 3)
    return (Rotation.from_quat(target_quaternion) * Rotation.from_matrix(body_to_site)).as_rotvec()
