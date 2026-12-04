"""Audited Aloha drive-target joints and gripper openness, without EEF remapping."""
import numpy as np

RAW_TO_UAS = [*range(6),32,*range(7,13),33]


def encode_state(native):
    value = np.asarray(native,np.float32)
    if value.shape!=(14,) or not np.isfinite(value).all():
        raise ValueError('Expected finite Aloha drive-target state14')
    if np.any((value[[6,13]]<0)|(value[[6,13]]>1)):
        raise ValueError('Aloha grippers must be openness in [0,1]')
    result = np.zeros(256,np.float32)
    result[RAW_TO_UAS] = value
    return result


def decode_action(action):
    value = np.asarray(action,np.float32)
    if value.ndim!=2 or value.shape[1]!=256 or not np.isfinite(value).all():
        raise ValueError('Expected finite [T,256] action chunk')
    native = value[:,RAW_TO_UAS].copy()
    native[:,[6,13]] = np.clip(native[:,[6,13]],0,1)
    return native


def camera_canvas(observation):
    # The training compositor retains native resolution and edge-pads the head
    # to the width of the two wrists. The service performs training resize.
    images = [np.asarray(observation['observation'][key]['rgb'])
              for key in ['head_camera','left_camera','right_camera']]
    if any(image.shape!=(480,640,3) or image.dtype!=np.uint8 for image in images):
        raise ValueError('RoboTwin training requires three native 640x480 RGB views')
    head = np.pad(images[0],((0,0),(320,320),(0,0)),mode='edge')
    return np.concatenate([head,np.concatenate(images[1:],axis=1)],axis=0)
