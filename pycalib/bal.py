import sys
import warnings
import cv2
import numpy as np
import pycalib

def bal_triangulate(camera_params, camera_indices, point_indices, points_2d):
    num_cameras = len(camera_params)
    assert camera_params.ndim == 2
    pycalib.util.check_observations(camera_indices, point_indices, points_2d)


    if camera_params.shape[1] ==9:
        # BAL -> full camera parameters
        camera_params, _ = bal_cam9_to_cam17(camera_params)
    assert camera_params.shape[1] == 17


    K = []
    D = []
    P = []
    for c in camera_params:
        r, t, k, d= pycalib.ba.decode_camera_param(c)
        K.append(k)
        D.append(d)
        P.append(k @ np.hstack((r, t)))
    K = np.array(K)
    D = np.array(D)
    P = np.array(P)

    Y_est, PIDs_ok = pycalib.calib.triangulateN(K, D, P, camera_indices, point_indices, points_2d)

    # Y[i] is the point of point_indices == i (NaN if not triangulated)
    n_points = point_indices.max() + 1
    Y = np.full((n_points, 3), np.nan)
    Y[np.array(PIDs_ok, dtype=int)] = Y_est.T
    return Y

def bal_recalib(camera_params, camera_indices, point_indices, points_2d):
    num_cameras = len(camera_params)
    assert camera_params.ndim == 2
    pycalib.util.check_observations(camera_indices, point_indices, points_2d)


    if camera_params.shape[1] ==9:
        # BAL -> full camera parameters
        camera_params, _ = bal_cam9_to_cam17(camera_params)
    assert camera_params.shape[1] == 17


    K = []
    D = []
    for c in camera_params:
        _, _, k, d= pycalib.ba.decode_camera_param(c)
        K.append(k)
        D.append(d)
    K = np.array(K)
    D = np.array(D)


    R, t, X, _ = pycalib.calib.excalibN(K, D, camera_indices, point_indices, points_2d)
    assert len(R) == num_cameras
    assert len(t) == num_cameras

    new_cameras = camera_params.copy()
    for i in range(num_cameras):
        new_cameras[i, 0:3] = cv2.Rodrigues(R[i])[0].reshape(-1)
        new_cameras[i, 3:6] = t[i].reshape(-1)

    return new_cameras, X

def bal_write(file, n_cameras, *, camera_params=None, points_3d=None, camera_indices=None, point_indices=None, points_2d=None):
    """ Write data in the BAL format to a binary file object

    The point IDs in the file must be 0, 1, ..., n_points-1.  If `point_indices` is not so
    (e.g., some IDs are missing), the IDs are renumbered with a warning, and only the points
    observed are written.  `points_3d[i]` is the point of ID i before renumbering.

    Returns
    -------
    pid_map : ndarray or None
        pid_map[new_id] is the original ID of each point written in the file
        (None if there are no observations).
    """
    assert all( [camera_indices is None, point_indices is None, points_2d is None] ) or all( [camera_indices is not None, point_indices is not None, points_2d is not None] )

    n_observations = 0
    pid_map = None
    if camera_indices is not None:
        n_observations = len(camera_indices)
        assert n_observations == len(point_indices)
        assert points_2d.shape == (n_observations, 2)

        point_indices = np.asarray(point_indices)
        pid_map, new_indices = np.unique(point_indices, return_inverse=True)
        if points_3d is not None:
            assert pid_map.max() < len(points_3d), f'point_indices ({pid_map.max()}) out of range of points_3d ({len(points_3d)})'
        n_used = len(pid_map)
        if not np.array_equal(pid_map, np.arange(n_used)) or (points_3d is not None and len(points_3d) != n_used):
            warnings.warn('bal_write(): point IDs are not 0, 1, ..., n_points-1.  They are renumbered so that the file is consistent.', stacklevel=2)
            if points_3d is not None:
                points_3d = np.asarray(points_3d)[pid_map]
            point_indices = new_indices.reshape(-1)

    n_points = 0
    if points_3d is not None:
        n_points = len(points_3d)
        assert points_3d.shape == (n_points, 3)
    elif n_observations > 0:
        n_points = len(pid_map)
        points_3d = np.zeros((n_points, 3))

    if camera_params is None:
        camera_params = np.zeros((n_cameras, 9))

    file.write(f'{n_cameras} {n_points} {n_observations}\n'.encode('utf-8'))

    if n_observations > 0:
        for c, p, uv in zip(camera_indices, point_indices, points_2d):
            file.write(f'{c} {p} {uv[0]} {uv[1]}\n'.encode('utf-8'))

    for i in camera_params.flatten():
        file.write(f'{i}\n'.encode('utf-8'))

    if n_points > 0:
        for i in points_3d.flatten():
            file.write(f'{i}\n'.encode('utf-8'))

    return pid_map

def bal_info(file):
    fp = pycalib.util.open_z(file, 'r')
    n_cameras, n_points, n_observations = map(int, fp.readline().split())
    return n_cameras, n_points, n_observations

# https://scipy-cookbook.readthedocs.io/items/bundle_adjustment.html
def bal_read(file, *, verify_correspondences=True, verify_indices=True, n_camparams=9):
    """
    read BAL data as-is without applying any conversions
    """

    n_cameras, n_points, n_observations = map(
        int, file.readline().split())

    camera_indices = np.empty(n_observations, dtype=int)
    point_indices = np.empty(n_observations, dtype=int)
    points_2d = np.empty((n_observations, 2))

    for i in range(n_observations):
        camera_index, point_index, x, y = file.readline().split()
        camera_indices[i] = int(float(camera_index))
        point_indices[i] = int(float(point_index))
        points_2d[i] = [float(x), float(y)]

    camera_params = np.empty(n_cameras * n_camparams)
    for i in range(n_cameras * n_camparams):
        camera_params[i] = float(file.readline())
    camera_params = camera_params.reshape((n_cameras, -1))

    points_3d = np.empty(n_points * 3)
    for i in range(n_points * 3):
        points_3d[i] = float(file.readline())
    points_3d = points_3d.reshape((n_points, -1))

    if verify_indices:
        assert np.all(camera_indices >= 0)
        assert np.all(camera_indices < n_cameras)
        assert np.all(point_indices >= 0)
        assert np.all(point_indices < n_points)

    if verify_correspondences:
        pid, count = np.unique(point_indices, return_counts=True)
        assert count.min() >= 2, 'some points are not observed by 2 cameras'

    camera_indices = camera_indices.astype(np.int32)
    point_indices = point_indices.astype(np.int32)

    return camera_params, points_3d, camera_indices, point_indices, points_2d

def bal_flip_uv(points_2d):
    """ converts 2D points in BAL to the OpenCV convention, i.e., (u, v) -> (u, -v)

    BAL uses the projection p = -P / P.z, i.e., the camera looks at -z and the y axis points up.
    Use this together with bal_cam9_to_cam14() or bal_cam9_to_cam17(), which convert the camera
    poses accordingly so that the 3D points are in front of the cameras (z > 0) and the 3D points
    in BAL can be used as-is.
    """
    return points_2d * np.array([1, -1])

# def bal_load_numpy(fp, *, use_initial_pose=True, need_uv_flip=True):
#     """
#     read BAL data with applying conversions
#     """
# 
#     # http://grail.cs.washington.edu/projects/bal/
# 
#     camera_params, points_3d, camera_indices, point_indices, points_2d = read_bal_data(fp)
# 
#     # Do we need to flip u,v directions?  (original BAL requires this since its projection model is p = -P / P.z)
#     if need_uv_flip:
#         #print('flipping UV', file=sys.stderr)
#         points_2d = - points_2d
# 
#     # Do we guess the initial pose by ourselves?
#     if use_initial_pose is False:
#         camera_params, points_3d = bal_recalib(camera_params, camera_indices, point_indices, points_2d)
# 
#     return camera_params, points_3d, camera_indices, point_indices, points_2d

def bal_cam9_to_cam17(camera_params):
    """ converts cameras with 9 params (r, t, f, k1, k2) to 17 params (r, t, f, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6) """
    n = camera_params.shape[0]
    c, m = bal_cam9_to_cam14(camera_params)
    c = np.hstack( [c, np.zeros((n, 3))] )
    m = np.concatenate( [m, [False, False, False]] )
    return c, m

def bal_cam9_to_cam14(camera_params):
    """ converts cameras with 9 params (r, t, f, k1, k2) to 14 params (r, t, f, cx, cy, k1, k2, p1, p2, k3)

    The camera poses are converted from the BAL convention (the camera looks at -z) to the OpenCV
    convention (the camera looks at +z).  The 2D points should be converted by bal_flip_uv().
    """
    n = camera_params.shape[0]
    assert camera_params.shape[1] == 9

    c = np.zeros((n, 14))
    m = np.ones(14, dtype=bool)

    # BAL camera (looks at -z, y up) -> OpenCV camera (looks at +z, y down):
    # x_cv = F x_bal with F = diag(1, -1, -1), i.e., R' = F R and t' = F t.
    # The 2D points should be converted by bal_flip_uv() accordingly.
    F = np.diag([1., -1., -1.])
    for i in range(n):
        R = cv2.Rodrigues(camera_params[i, :3])[0]
        c[i, :3] = cv2.Rodrigues(F @ R)[0].flatten() # r
    c[:, 3:6] = camera_params[:, 3:6] @ F # t (F is symmetric)
    c[:, 6] = camera_params[:, 6] # f
    m[7:9] = False # cx, cy
    c[:, 9:11] = camera_params[:, 7:9] # k1, k2
    m[11:14] = False # p1, p2, k3

    return c, m

