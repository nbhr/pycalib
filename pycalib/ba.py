import cv2
import numpy as np
import warnings
from scipy.sparse import lil_matrix
from scipy.optimize import least_squares

import matplotlib.pyplot as plt

import pycalib.plot
import pycalib.calib
import pycalib.util

# https://scipy-cookbook.readthedocs.io/items/bundle_adjustment.html

def sqrt_symmetric_2x2_mat(m_Nx2x2):
    """ Compute the sqrt of symmetric and positive semi-definite 2x2 matrices

    https://en.wikipedia.org/wiki/Square_root_of_a_2_by_2_matrix

    Parameters
    ----------
    m_Nx2x2 : ndarray
        a N x 2 x 2 array (each 2x2 matrix must be symmetric and positive semi-definite).
        The result for a semi-definite (singular) matrix is singular too.

    Returns
    -------
    sq_Nx2x2 : ndarray
        the sqrt of m_Nx2x2
    """

    N = m_Nx2x2.shape[0]
    assert m_Nx2x2.shape == (N,2,2)
    assert np.allclose(m_Nx2x2, np.transpose(m_Nx2x2, axes=(0,2,1))), "m_Nx2x2 must be symmetric"

    # det can be slightly negative for semi-definite matrices due to round-off errors
    s = np.sqrt(np.clip(np.linalg.det(m_Nx2x2), 0, None))
    t = np.sqrt(np.clip(np.trace(m_Nx2x2, axis1=1, axis2=2) + 2*s, 0, None))
    assert s.shape == (N,)
    assert t.shape == (N,)
    # sqrt of a zero matrix is a zero matrix
    with np.errstate(divide='ignore', invalid='ignore'):
        sq = (1/t).reshape((-1,1,1)) * (m_Nx2x2 + s.reshape((-1,1,1))*np.eye(2))
    sq[t == 0] = 0
    assert sq.shape == (N, 2, 2)

    return sq

def rotate(points, rot_vecs):
    """Rotate points by given rotation vectors.

    Rodrigues' rotation formula is used.
    see also https://github.com/strasdat/Sophus/blob/master/sophus/so3.hpp#L257
    """
    theta = np.linalg.norm(rot_vecs, axis=1)[:, np.newaxis]
    with np.errstate(invalid='ignore'):
        v = rot_vecs / theta
        v = np.nan_to_num(v)
    dot = np.sum(points * v, axis=1)[:, np.newaxis]
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)

    return cos_theta * points + sin_theta * np.cross(v, points) + dot * (1 - cos_theta) * v

def project(points, camera_params):
    """Convert 3-D points to 2-D by projecting onto images."""

    assert camera_params.shape[1] == 17

    points_proj = rotate(points, camera_params[:, :3])
    points_proj += camera_params[:, 3:6]
    points_proj = points_proj[:, :2] / points_proj[:, 2, np.newaxis]

    fx = camera_params[:, 6]
    fy = camera_params[:, 6]
    cx = camera_params[:, 7]
    cy = camera_params[:, 8]
    k1 = camera_params[:, 9]
    k2 = camera_params[:, 10]
    p1 = camera_params[:, 11]
    p2 = camera_params[:, 12]
    k3 = camera_params[:, 13]
    k4 = camera_params[:, 14]
    k5 = camera_params[:, 15]
    k6 = camera_params[:, 16]

    n = np.sum(points_proj**2, axis=1)
    n2 = n**2
    n3 = n2 * n
    kdist = (1 + k1 * n + k2 * n2 + k3 * n3) / (1 + k4 * n + k5 * n2 + k6 * n3)
    pdist = 2 * points_proj[:,0] * points_proj[:,1]
    u = points_proj[:,0]*kdist + p1*pdist + p2*(n+2*points_proj[:,0]**2)
    v = points_proj[:,1]*kdist + p2*pdist + p1*(n+2*points_proj[:,1]**2)

    points_proj[:, 0] = fx*u + cx
    points_proj[:, 1] = fy*v + cy

    return points_proj

def x2c(x, c0, mask):
    """Reconstruct a full (N, D) parameter array from the optimization vector
    `x` and a base array `c0`, according to `mask` (0 = fixed/taken from `c0`,
    a unique positive int = free/independent, a positive int shared by
    several entries = those entries are tied to a single free variable).

    Used both for camera parameters (N=num of cameras, D=17) and 3D points
    (N=num of points, D=3).
    """
    params = c0.copy()
    n_rows, n_dof = c0.shape

    if mask.shape == (n_dof,):
        # 1D == shared mask
        n_params = np.sum(mask)
        n_params_total = n_rows * n_params
        params[:, mask] = x[:n_params_total].reshape((n_rows, n_params))
    else:
        # 2D == row-wise mask
        assert mask.shape == (n_rows, n_dof)

        if mask.dtype == bool:
            n_params_total = np.sum(mask != 0)
            params = params.flatten()
            params[mask.flatten()] = x[:n_params_total]
            params = params.reshape((n_rows, n_dof))
        else:
            assert mask.dtype == int
            # column (0-based) of each nonzero mask value among the sorted
            # nonzero unique values. NOTE: do not derive this from a
            # rank-among-ALL-unique-values minus one -- if `mask` happens to
            # contain no 0 (fixed) entries at all, 0 is absent from the
            # unique-value set, and "rank - 1" silently shifts every column
            # by one (wrapping around to -1 for the smallest value).
            uval = np.unique(mask)
            nz_uval = uval[uval != 0]
            col = np.searchsorted(nz_uval, mask)
            valid = mask != 0
            params[valid] = x[col[valid]]
            n_params_total = len(nz_uval)

    assert params.shape == (n_rows, n_dof)
    return params, n_params_total

def c2x(c, mask):
    assert c.shape == mask.shape

    if mask.dtype == bool:
        x = c[mask != 0].flatten()
    else:
        assert mask.dtype == int
        uval, uval_indices = np.unique(mask, return_index=True)
        x = c.flatten()[uval_indices[np.where(uval != 0)[0]]]

    return x

def reprojection_error(params, n_cameras, n_points, camera_indices, point_indices, points_2d, mask, point_mask, weights, inv_stdev, cam0, points_3d0):
    """Compute residuals.

    `params` contains camera parameters and 3-D coordinates.
    """
    camera_params, n_params = x2c(params, cam0, mask)
    points_3d, n_point_params = x2c(params[n_params:], points_3d0, point_mask)
    points_proj = project(points_3d[point_indices], camera_params[camera_indices])
    e = points_proj - points_2d
    if inv_stdev is not None:
        e = np.einsum('kij,kj->ki', inv_stdev, e)
    return (e * weights[:,None]).ravel()

def bundle_adjustment_sparsity(n_cameras, n_points, camera_indices, point_indices, mask, point_mask):
    # returns a m-by-n binary matrix
    # m: observations (num of 2d point x 2 (= u, v))
    # n: parameters (free camera params + free 3d point coordinates)

    assert len(mask.shape) == 2
    assert mask.dtype == int
    assert point_mask.shape == (n_points, 3)
    assert point_mask.dtype == int

    def nonzero_columns(m):
        # sorted nonzero unique values of `m`, and (for every entry of `m`)
        # its 0-based column position among those nonzero values. NOTE: the
        # column position is only meaningful where the entry itself is != 0
        # -- do not derive it from "rank among ALL unique values minus one",
        # since if `m` has no 0 (fixed) entries at all, 0 is absent from the
        # unique-value set and that would silently shift every column by one.
        uval = np.unique(m)
        nz_uval = uval[uval != 0]
        return nz_uval, np.searchsorted(nz_uval, m)

    # find the free column per camera parameter
    cam_nz, cam_col = nonzero_columns(mask)
    n_params = len(cam_nz)

    # find the free column per 3D point coordinate
    pt_nz, pt_col = nonzero_columns(point_mask)
    n_point_params = len(pt_nz)

    m = camera_indices.size * 2
    n = n_params + n_point_params
    A = lil_matrix((m, n), dtype=int)

    # for each camera
    for i in range(len(mask)):
        idx = np.where(camera_indices == i)[0]
        u = np.unique(cam_col[i, mask[i, :] != 0])

        for j in u:
            A[2 * idx, j] = 1
            A[2 * idx+1, j] = 1

    # for each 3D point coordinate (x, y, z), skipping fixed entries
    i = np.arange(camera_indices.size)
    obs_valid = point_mask[point_indices, :] != 0
    obs_col = pt_col[point_indices, :]
    for s in range(3):
        valid = obs_valid[:, s]
        rows = i[valid]
        cols = n_params + obs_col[valid, s]
        A[2 * rows, cols] = 1
        A[2 * rows + 1, cols] = 1

    #print(A.toarray())
    return A

def bundle_adjustment(camera_params, points_3d, camera_indices, point_indices, points_2d, *, verbose=2, mask=None, point_mask=None, weights=None, loss='linear', cov=None):
    """
    Optimize camera poses and intrinsics non-linearly

    Parameters
    ----------
    camera_params : ndarray
        C x 17 array of camera parameters (rvec, tvec, f, u0, v0, k1, k2, p1, p2, k3, k4, k5, k6)
    points_3d : ndarray
        M x 3 array of 3D points
    camera_indices : ndarray
        N array of camera indices. points_3d[point_indices[i]] is observed by camera_indices[i] at points_2d[i]
    point_indices : ndarray
        N array of point indices. points_3d[point_indices[i]] is observed by camera_indices[i] at points_2d[i]
    points_2d: ndarray
        N x 2 array of 2D points.  points_3d[point_indices[i]] is observed by camera_indices[i] at points_2d[i]
    mask: ndarray
        A bool array of length 17 or a Cx17 bool matrix to specify the camera parameters to optimize.
    point_mask: ndarray
        A bool array of length 3 or a Mx3 bool matrix to specify which 3D point coordinates to optimize
        (same 0=fixed / unique=independent / shared=tied semantics as `mask`).  Defaults to all points free.
    weights:
        N array of weights to scale the error at each point.  Set 0 to ignore the point.
    verbose: int
        {0, 1, 2}.  See `verbose` arg of `scipy.optimize.least_squares()`.
    loss: str or callable
        `linear`, `soft_l1`, `huber`, `cauchy`, or `arctan`.  See `loss` arg of `scipy.optimize.least_squares()`.
    cov: ndarray
        N x 2 x 2 array of covariance matrices of 2D points.  Each must be symmetric and positive definite.

    Returns
    -------
    camera_params : ndarray
        C x 17 array of camera parameters (rvec, tvec, f, u0, v0, k1, k2, p1, p2, k3, k4, k5, k6)
    points_3d : ndarray
        M x 3 array of 3D points
    reproj : float
        reprojection error (RMSE) in pixels.  The weighted RMSE sqrt(sum_i |w_i r_i|^2 / sum_i w_i^2) if `weights` is given.  `cov` is not used.
    res : OptimizeResult
        output of `scipy.optimize.least_squares()`


    ToDo
    ----
    - add bounds support
    - [x] static 3D points
    - [x] shared camera intrinsic params == moving camera
    - [x] shared camera extrinsic params == zoom camera
    """

    n_cameras = camera_params.shape[0]
    n_points = points_3d.shape[0]
    n_observations = points_2d.shape[0]

    assert camera_params.shape[1] == 17, camera_params.shape[1]
    pycalib.util.check_observations(camera_indices, point_indices, points_2d)

    # mask is 2D int>=0
    if mask is None:
        mask = np.ones(camera_params.shape, dtype=bool)
    elif mask.shape == (17,):
        # 1D -> 2D
        mask = np.tile(mask, (len(camera_params), 1))
    if mask.dtype == bool:
        m = np.arange(len(mask.flatten())).reshape(mask.shape) + 1
        m[mask == 0] = 0
        mask = m
    assert mask.dtype == int
    assert mask.shape == camera_params.shape
    assert np.min(mask) >= 0

    # point_mask is 2D int>=0, same convention as mask
    if point_mask is None:
        point_mask = np.ones(points_3d.shape, dtype=bool)
    elif point_mask.shape == (3,):
        # 1D -> 2D
        point_mask = np.tile(point_mask, (n_points, 1))
    if point_mask.dtype == bool:
        m = np.arange(len(point_mask.flatten())).reshape(point_mask.shape) + 1
        m[point_mask == 0] = 0
        point_mask = m
    assert point_mask.dtype == int
    assert point_mask.shape == points_3d.shape
    assert np.min(point_mask) >= 0

    # weight is 1D
    if weights is None:
        weights = np.ones(len(point_indices))
    assert weights.ndim == 1
    assert len(weights) == point_indices.shape[0]

    # cov is No x 2 x 2
    if cov is not None:
        assert cov.shape == (n_observations, 2, 2), f'{cov.shape} != {n_observations}x2x2'
        assert np.allclose(cov, np.transpose(cov, axes=(0,2,1))), "cov must be symmetric"

        # Standard deviation matrix == sqrt of covariance matrix
        # https://en.wikipedia.org/wiki/Standard_deviation#Standard_deviation_matrix
        # whitening needs the inverse, so cov must be positive definite (not semi-definite)
        assert np.all(np.linalg.eigvalsh(cov)[:,0] > 0), "cov must be positive definite"
        stdev = sqrt_symmetric_2x2_mat(cov)
        inv_stdev = np.linalg.inv(stdev)
        assert inv_stdev.shape == (n_observations, 2, 2)
    else:
        inv_stdev = None

    camera_params0 = camera_params.copy()
    points_3d0 = points_3d.copy()

    A = bundle_adjustment_sparsity(n_cameras, n_points, camera_indices, point_indices, mask, point_mask)

    x0 = np.hstack((c2x(camera_params, mask), c2x(points_3d, point_mask)))

    res = least_squares(reprojection_error, x0, jac_sparsity=A, verbose=verbose, x_scale='jac', ftol=1e-4, method='trf', loss=loss, args=(n_cameras, n_points, camera_indices, point_indices, points_2d, mask, point_mask, weights, inv_stdev, camera_params0, points_3d0))

    camera_params, n = x2c(res.x, camera_params0, mask)

    points_3d, n_point = x2c(res.x[n:], points_3d0, point_mask)

    e = reprojection_error(res.x, n_cameras, n_points, camera_indices, point_indices, points_2d, mask, point_mask, weights, None, camera_params0, points_3d0).reshape((-1, 2))
    assert( len(e) == n_observations )
    # RMSE of the reprojection error in pixels, i.e., sqrt(sum_i |w_i r_i|^2 / sum_i w_i^2).
    # This is the plain RMSE if all the weights are 1, and ignores the points of weight 0.
    # `cov` is not used here so that the error is in pixels.
    e = np.sqrt(np.sum(e**2) / np.sum(weights**2))

    return camera_params, points_3d, e , res

def encode_camera_params(R_Nx3x3, T_Nx3, K_Nx3x3, D_Nx8):
    N = len(R_Nx3x3)
    assert R_Nx3x3.shape == (N, 3, 3), R_Nx3x3.shape
    assert T_Nx3.shape == (N, 3, 1), T_Nx3.shape
    assert K_Nx3x3.shape == (N, 3, 3), K_Nx3x3.shape
    assert D_Nx8.shape == (N, 8), D_Nx8.shape

    p = []
    for r, t, k, d in zip(R_Nx3x3, T_Nx3, K_Nx3x3, D_Nx8):
        p.append( encode_camera_param(r, t, k, d) )
    p = np.array(p)

    assert p.shape == (N, 17)

    return p


def decode_camera_params(params_Nx17):
    N = len(params_Nx17)
    assert params_Nx17.shape == (N, 17)

    R = []
    T = []
    K = []
    D = []

    for p in params_Nx17:
        r, t, k, d = decode_camera_param(p)
        R.append(r)
        T.append(t)
        K.append(k)
        D.append(d)

    R = np.array(R)
    T = np.array(T)
    K = np.array(K)
    D = np.array(D)

    assert R.shape == (N, 3, 3), R.shape
    assert T.shape == (N, 3, 1), T.shape
    assert K.shape == (N, 3, 3), K.shape
    assert D.shape == (N, 8), D.shape

    return R, T, K, D


def encode_camera_param(rmat, tvec, K, distCoeffs):
    """
    Convert camera parameters for optimization (mat -> 17 params)

    The 17 params have a single focal length f (= K[0,0]) and no skew.
    """
    pycalib.util.warn_if_not_square_pixel(K, 'encode_camera_param')

    x = np.zeros(17)
    x[:3] = cv2.Rodrigues(rmat)[0].reshape(-1)
    x[3:6] = tvec.reshape(-1)
    x[6] = K[0,0]
    x[7] = K[0,2]
    x[8] = K[1,2]
    distCoeffs = np.asarray(distCoeffs).reshape(-1)
    if len(distCoeffs) > 8:
        # k1, k2, p1, p2, k3, k4, k5, k6 are the first 8 in OpenCV (followed by s1-s4, tauX, tauY)
        warnings.warn(f'encode_camera_param() supports 8 distortion coefficients (k1, k2, p1, p2, k3, k4, k5, k6), but {len(distCoeffs)} are given.  The rest {distCoeffs[8:].tolist()} are ignored.', stacklevel=2)
        distCoeffs = distCoeffs[:8]
    x[9:9+len(distCoeffs)] = distCoeffs
    return x

def decode_camera_param(x):
    """
    Convert optimized camera parameters (17 params -> mat)
    """

    rmat = cv2.Rodrigues(x[:3])[0]
    tvec = x[3:6].reshape((3, 1))
    K = np.eye(3)
    K[0,0] = x[6]
    K[1,1] = x[6]
    K[0,2] = x[7]
    K[1,2] = x[8]
    distCoeffs = x[9:17]
    return rmat, tvec, K, distCoeffs

def make_mask(r, t, *, f=False, u0=False, v0=False, k1=False, k2=False, p1=False, p2=False, k3=False, k4=False, k5=False, k6=False):
    """
    Generate a mask to indicate the parameters to be optimized

    Parameters
    ----------
    r : bool
        Optimize the rotation matrix if True
    t : bool
        Optimize the translation vector if True
    f : bool
        Optimize the focal length if True
    u0 : bool
        Optimize u0 if True
    v0 : bool
        Optimize v0 if True
    k1 : bool
        Optimize k1 if True
    k2 : bool
        Optimize k2 if True
    p1 : bool
        Optimize p1 if True
    p2 : bool
        Optimize p2 if True
    k3 : bool
        Optimize k3 if True
    k4 : bool
        Optimize k4 if True
    k5 : bool
        Optimize k5 if True
    k6 : bool
        Optimize k6 if True
    """

    r = np.tile(r, 3)
    t = np.tile(t, 3)
    return np.concatenate([r, t, [f, u0, v0, k1, k2, p1, p2, k3, k4, k5, k6]]).astype(bool)

"""
def excalib2_ba(p1, p2, A1, d1, A2, d2, *, verbose=0):
    R, t, E, status, X = pycalib.calib.excalib2(p1, p2, A1, d1, A2, d2)
    assert np.all(status == 1)

    # BA
    Nc = 2
    Np = X.shape[1]

    ## Camera parameters
    camera_params = np.array([
        encode_camera_param( np.eye(3), np.zeros((3,1)), A1, np.zeros(5) if d1 is None else d1 ),
        encode_camera_param( R,         t,               A2, np.zeros(5) if d2 is None else d2 ),
    ])

    ## camera_indices[i] == the camera observes point_2d[i,:]
    camera_indices = np.repeat(np.arange(Nc), Np)

    ## point_indices[i] == the 3D point behind point_2d[i,:]
    point_indices = np.tile(np.arange(Np), Nc)

    ## Optimization target
    ## R, t, f, u0, v0, k1, k2, p1, p2, k3, k4, k5, k6
    mask = make_mask(True, True, False, False, False, False, False, False, False, False)

    ## 3D est (Np, 3)
    X_est = X.T

    ## 2D est (Nc, Np, 2)
    p1 = pycalib.calib.transpose_to_col(p1, 2).astype(float)
    p2 = pycalib.calib.transpose_to_col(p2, 2).astype(float)
    x_est = np.array( [ p1, p2 ] )

    ## optim
    cam_opt, X_opt, _, ret = bundle_adjustment(camera_params, X_est, camera_indices, point_indices, x_est.reshape((-1, 2)), mask=mask, verbose=verbose)

    rmat1, tvec1, k1, d1 = decode_camera_param(cam_opt[0])
    rmat2, tvec2, k2, d2 = decode_camera_param(cam_opt[1])

    assert np.allclose(k1, A1)
    assert np.allclose(k2, A2)
    assert np.count_nonzero(d1) == 0
    assert np.count_nonzero(d2) == 0

    #c1 = R1 x + t1
    #c2 = R2 x + t2
    #x = R1.T @ (c1 - t1)
    #c2 = R2 R1.T (c1 - t1) + t2

    R = rmat2 @ rmat1.T
    t = tvec2 - R @ tvec1
    X = rmat1 @ X_opt.T  + tvec1
    E = pycalib.calib.skew(t) @ R

    return R, t, E, status, X
"""

