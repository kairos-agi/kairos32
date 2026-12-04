# SPDX-License-Identifier: Apache-2.0
import numpy as np

def rpy_xyz_to_rotmat(rpy):
    """Convert extrinsic XYZ roll/pitch/yaw to rotation matrices.

    The convention matches ``scipy Rotation.from_euler('xyz', ...)``:
    ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`` for column vectors.
    """
    x = np.asarray(rpy, dtype=np.float64)
    if x.shape[-1] != 3:
        raise ValueError(f'expected [...,3] RPY input, got {x.shape}')
    roll, pitch, yaw = np.moveaxis(x, -1, 0)
    sr, cr = np.sin(roll), np.cos(roll)
    sp, cp = np.sin(pitch), np.cos(pitch)
    sy, cy = np.sin(yaw), np.cos(yaw)
    out = np.empty(x.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = cy * cp
    out[..., 0, 1] = cy * sp * sr - sy * cr
    out[..., 0, 2] = cy * sp * cr + sy * sr
    out[..., 1, 0] = sy * cp
    out[..., 1, 1] = sy * sp * sr + cy * cr
    out[..., 1, 2] = sy * sp * cr - cy * sr
    out[..., 2, 0] = -sp
    out[..., 2, 1] = cp * sr
    out[..., 2, 2] = cp * cr
    return out

def quat_to_rotmat(q, order='xyzw'):
    q=np.asarray(q,dtype=np.float64).reshape(4)
    if order=='wxyz': q=q[[1,2,3,0]]
    n=np.linalg.norm(q)
    if n < 1e-12: return np.eye(3)
    x,y,z,w=q/n
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)], [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)], [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]], np.float64)

def rotmat_to_quat(R):
    R=np.asarray(R,dtype=np.float64).reshape(3,3); tr=np.trace(R)
    if tr>0:
        s=np.sqrt(tr+1)*2; w=.25*s; x=(R[2,1]-R[1,2])/s; y=(R[0,2]-R[2,0])/s; z=(R[1,0]-R[0,1])/s
    else:
        i=int(np.argmax(np.diag(R)))
        if i==0: s=np.sqrt(1+R[0,0]-R[1,1]-R[2,2])*2; x=.25*s; y=(R[0,1]+R[1,0])/s; z=(R[0,2]+R[2,0])/s; w=(R[2,1]-R[1,2])/s
        elif i==1: s=np.sqrt(1-R[0,0]+R[1,1]-R[2,2])*2; x=(R[0,1]+R[1,0])/s; y=.25*s; z=(R[1,2]+R[2,1])/s; w=(R[0,2]-R[2,0])/s
        else: s=np.sqrt(1-R[0,0]-R[1,1]+R[2,2])*2; x=(R[0,2]+R[2,0])/s; y=(R[1,2]+R[2,1])/s; z=.25*s; w=(R[1,0]-R[0,1])/s
    q=np.array([x,y,z,w]); q/=max(np.linalg.norm(q),1e-12)
    if q[3]<0: q=-q
    return q.astype(np.float32)

def rotmat_to_rot6d(R):
    R=np.asarray(R); return np.asarray([R[0,0],R[1,0],R[2,0],R[0,1],R[1,1],R[2,1]],np.float32)
def rot6d_to_rotmat(x):
    x=np.asarray(x,float).reshape(6); a=x[:3]; b=x[3:]; a/=max(np.linalg.norm(a),1e-12); b=b-a*np.dot(a,b); b/=max(np.linalg.norm(b),1e-12); c=np.cross(a,b); return np.stack([a,b,c],1)
def relative_pose(anchor_p, anchor_q, target_p, target_q):
    # Left increment expressed in the fixed chunk-anchor camera frame C_t.
    Ra=quat_to_rotmat(anchor_q); Rt=quat_to_rotmat(target_q); return np.asarray(target_p)-np.asarray(anchor_p), Rt@Ra.T
def transform_pose(p,q,T, *, rotation_only=False):
    T=np.asarray(T,float).reshape(4,4); R=T[:3,:3]; t=T[:3,3]; p2=R@np.asarray(p)+ (0 if rotation_only else t); q2=rotmat_to_quat(R@quat_to_rotmat(q)); return p2.astype(np.float32),q2
