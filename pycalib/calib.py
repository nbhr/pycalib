import numpy as np
import cv2
import pycalib
from pycalib.util import transpose_to_col
from skimage.transform import SimilarityTransform, EuclideanTransform

def signed_epipolar_distance(x1h_Nx3, x2h_Nx3, F):
    """
    Signed distance (in pixels) from x2 to the epipolar line F @ x1 in the second image.
    The homogeneous points x1h_Nx3 and x2h_Nx3 must be normalized as w = 1, i.e., (u, v, 1).
    """
    assert x1h_Nx3.shape[1] == 3
    assert x2h_Nx3.shape[1] == 3
    l2_3xN = F @ x1h_Nx3.T
    den = np.linalg.norm(l2_3xN[:2,:], axis=0)
    num = np.einsum('ni,in->n', x2h_Nx3, l2_3xN)
    return num / den

def signed_sampson_error(x1h_Nx3, x2h_Nx3, F):
    assert x1h_Nx3.shape[1] == 3
    assert x2h_Nx3.shape[1] == 3
    l1_3xN = F.T @ x2h_Nx3.T
    l2_3xN = F @ x1h_Nx3.T
    num = np.einsum('ni,in->n', x2h_Nx3, l2_3xN)
    den = np.sum(l1_3xN[:2,:]**2, axis=0) + np.sum(l2_3xN[:2,:]**2, axis=0)
    return num / np.sqrt(den)

def undistort_points(pt2d, cameraMatrix, distCoeffs, criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 1000, 1e-8)):
    #return cv2.undistortPoints(pt2d, cameraMatrix, distCoeffs, P=cameraMatrix)
    # https://stackoverflow.com/questions/62170402/opencv-undistort-for-images-and-undistortpoints-are-inconsistent
    # https://github.com/opencv/opencv/issues/20736
    # cv2.undistortPointsIter was removed in OpenCV 5.0; cv2.undistortPoints() gained
    # the same `criteria` parameter, so fall back to it when the former is unavailable.
    if hasattr(cv2, 'undistortPointsIter'):
        return cv2.undistortPointsIter(pt2d, cameraMatrix, distCoeffs, np.eye(3), cameraMatrix, criteria)
    return cv2.undistortPoints(pt2d, cameraMatrix, distCoeffs, R=np.eye(3), P=cameraMatrix, criteria=criteria)


def distort_points(pt2d, cameraMatrix, distCoeffs):
    # a bit tricky.
    # http://answers.opencv.org/question/148670/re-distorting-a-set-of-points-after-camera-calibration/

    pt2d = np.ascontiguousarray(pt2d)

    # step1. **undistort** without dist & P to get normalized coord.
    n2d = cv2.undistortPoints(pt2d, cameraMatrix, distCoeffs=None, P=None)

    # step2. get homogeneous coord
    n3d = cv2.convertPointsToHomogeneous(n2d)

    # step3. project WITH dist, and R=I, t=0
    pt2d_d = cv2.projectPoints(n3d, np.zeros(3), np.zeros(3), cameraMatrix, distCoeffs)[0]

    return pt2d_d

def excalib(p1, p2, A, d):
    """
    Returns R, t satisfying x2 = R * x1 + t (= p1 will be the world camera)
    """
    p1 = transpose_to_col(p1, 2).reshape((-1,1,2)).astype(float)
    p2 = transpose_to_col(p2, 2).reshape((-1,1,2)).astype(float)

    # Undistort
    n1 = undistort_points(p1, A, d)
    n2 = undistort_points(p2, A, d)

    E, status = cv2.findEssentialMat(n1, n2, A, method=cv2.RANSAC, prob=0.999, threshold=3.0)
    _, R, t, _ = cv2.recoverPose(E, n1, n2, A, mask=status)
    return R, t, E, status

def recoverPose2(E, n1, n2, K1, K2, mask):
    """
    Decompose E into R and t satisfying x2 = R x1 + t, by the cheirality check of the inliers.

    `mask` is the inlier mask (e.g., given by cv2.findFundamentalMat).  If None, all the points
    are used.  The returned 3D points X (3xN) are triangulated for all the points including the
    outliers; use `mask` to select the inliers.
    """
    n1 = n1.reshape((-1, 2))
    n2 = n2.reshape((-1, 2))
    if mask is None:
        inliers = np.ones(len(n1), dtype=bool)
    else:
        inliers = np.asarray(mask).reshape(-1) > 0
        assert len(inliers) == len(n1), (len(inliers), len(n1))
    R2a, R2b, t2 = cv2.decomposeEssentialMat(E)
    R1 = np.eye(3)
    t1 = np.zeros((3,1))

    def z_count(R1, t1, R2, t2, K1, K2, n1, n2):
        """
        Count number of points appeared in front of the cameras
        """
        P1 = K1 @ np.hstack((R1, t1))
        P2 = K2 @ np.hstack((R2, t2))
        Xh1 = cv2.triangulatePoints(P1, P2, n1, n2)
        Xh1 /= Xh1[3,:]
        z1 = np.sum(Xh1[2,inliers]>0)  # num of positive z inliers in Cam1 coordinate system
        Xh2 = R2 @ Xh1[:3,:] + t2
        z2 = np.sum(Xh2[2,inliers]>0)  # num of positive z inliers in Cam2 coordinate system
        return (z1 + z2), Xh1[:3,:]

    zmax = -1
    for R2x, t2x in [[R2a, t2], [R2a, -t2], [R2b, t2], [R2b, -t2]]:
        z, Xx = z_count(R1, t1, R2x,  t2x, K1, K2, n1.T, n2.T)
        if zmax < z:
            zmax = z
            R2_est = R2x
            t2_est = t2x
            X_est = Xx

    return R2_est, t2_est, X_est

def excalib2(p1, p2, A1, d1, A2, d2):
    """
    Returns R, t satisfying x2 = R * x1 + t (= p1 will be the world camera)

    Returns R, t, E, status, X.  `status` is the RANSAC inlier mask, and X (3xN) is the
    triangulated 3D points of all the input points including the outliers.
    """
    p1 = transpose_to_col(p1, 2).reshape((-1,1,2)).astype(float)
    p2 = transpose_to_col(p2, 2).reshape((-1,1,2)).astype(float)

    # Undistort
    n1 = undistort_points(p1, A1, d1)
    n2 = undistort_points(p2, A2, d2)
    
    # Find E
    F, status = cv2.findFundamentalMat(n1, n2, cv2.FM_RANSAC)
    E = A2.T @ F @ A1
    E = E / np.linalg.norm(E)

    # Decompose E
    R, t, X = recoverPose2(E, n1, n2, A1, A2, mask=status)
    return R, t, E, status, X

def skew(x):
    """
    Returns the skew-symmetric matrix [x]_\times of vector x.
    """
    x = x.flatten()
    return np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])


def pose_registration_R(N, Rt_pairs):
    """
    Subfunction for pose_registration
    """
    A = []
    for (i, j), Rt in Rt_pairs.items():
        Rij = Rt[0:3,0:3]
        x = np.zeros((3, N*3))
        x[:, i*3:i*3+3] = -Rij
        x[:, j*3:j*3+3] = np.eye(3)
        A.append(x)
    A = np.vstack(A)

    # solve Ax=0
    w, v = np.linalg.eigh(A.T @ A)
    err = np.sum(w[0:3]) / np.sum(w)
    R = v[:,0:3]

    # find a set of coeffs to make R0 be I
    k = np.linalg.inv(R[:3, :3])
    R = R @ k

    # force R to be SO(3)
    for i in range(N):
        u, _, vt = np.linalg.svd(R[i*3:i*3+3,:])
        R[i*3:i*3+3,:] = u @ vt

    # let R[0] be identity
    k = np.linalg.inv(R[0:3,0:3])
    for i in range(1, N):
        R[i*3:i*3+3,:] = R[i*3:i*3+3,:] @ k
    R[0:3,0:3] = np.eye(3,3)

    return R, err


def pose_registration_T(N, Rt_pairs, R_w2c):
    """
    Subfunction for pose_registration

    Does not work if camera motion is collinear
    """

    B = []
    for (i, j), Rt in Rt_pairs.items():
        Tij = Rt[0:3,3]
        Ri = R_w2c[3*i:3*i+3]
        Rj = R_w2c[3*j:3*j+3]
        # T vector -> skew-symmetric matrix
        Tij = skew(Tij)
        x = np.zeros((3, N*3))
        x[:, 3*i:3*i+3] = Tij @ Rj @ Ri.T
        x[:, 3*j:3*j+3] = -Tij
        B.append(x)
    B = np.vstack(B)

    # solve Bx=0
    _, s, vt = np.linalg.svd(B.T @ B)
    err = np.sum(s[-4:]) / np.sum(s)
    # null-space has 4-dim = any-translation for x/y/z + global-scale
    k = vt.T[:,-4:]
    # find a set of coeffs to make t0 be (0, 0, 0)
    _, s, vt = np.linalg.svd(k[0:3,:])
    T = k @ vt[3,:].T
    T = T / np.linalg.norm(T[3:6])
    # overwrite noisy zeros in t0
    T[0:3] = 0

    # fix T sign by a majority vote over all pairs
    # (each pair votes by the sign of the inner product between the observed
    # Tij and the estimated one)
    vote = 0
    for (i, j), Rt in Rt_pairs.items():
        Tij = Rt[0:3,3]

        Ri = R_w2c[3*i:3*i+3,:]
        Rj = R_w2c[3*j:3*j+3,:]
        Ti = T[3*i:3*i+3]
        Tj = T[3*j:3*j+3]

        # compare Tij with the estimated one
        tij = - Rj @ Ri.T @ Ti + Tj
        vote += np.sign(tij @ Tij)

    if vote < 0:
        T = -T

    return T, err


def pose_registration(N, Rt_pairs, get_c2w=False):
    """
    Global pose registration from pair-wise R_ij, t_ij. The output R_i, t_i are W2C by default, i.e., they satisfy x_i = R_i x_w + t_i .

    Parameters
    ----------
    N : int
        Number of cameras
    Rt_pairs : dict
        2D dict of R_ij, t_ij where Rt_pairs[i,j] holds R_ij, t_ij satisfying x_j = R_ij x_i + t_ij .
    get_c2w : Bool
        Output C2W rotation and translation. That is, R_i and t_i satisfy x_w = R_i x_i + t_i .

    Returns
    -------
    R : ndarray
        3N x 3 array of rotation matrices (W2C, or C2W if get_c2w is True)
    t : ndarray
        3N x 1 array of translation vectors (W2C, or C2W if get_c2w is True)
    Rerr : float
        residual of the rotation registration
    Terr : float
        residual of the translation registration

    Notes
    -----
    Martinec and Padjla. "Robust Rotation and Translation Estimation in Multiview Reconstruction," CVPR 2007.
    Nianjuan Jiang, Zhaopeng Cui, and Ping Tan. "A global linear method for camera pose registration," ICCV 2013.
    """

    #print(Rt_pairs)
    R_w2c, Rerr = pose_registration_R(N, Rt_pairs)
    #print(R_w2c, Rerr)
    T_w2c, Terr = pose_registration_T(N, Rt_pairs, R_w2c)
    #print(T_w2c, Terr)

    T_w2c = T_w2c.reshape((-1,1))

    # W2C -> C2W
    if get_c2w is True:
        R_c2w = np.zeros_like(R_w2c)
        T_c2w = np.zeros_like(T_w2c)
        for i in range(N):
            R_c2w[i*3:i*3+3,:] = R_w2c[i*3:i*3+3,:].T
            T_c2w[i*3:i*3+3] = - R_c2w[i*3:i*3+3,:] @ T_w2c[i*3:i*3+3]
        return R_c2w, T_c2w, Rerr, Terr

    return R_w2c, T_w2c, Rerr, Terr

def quat2mat(q):
    """
    Quaternion to rotation matrix conversion

    q = (x, y, z, w) is a unit quaternion in the scalar-last (Hamilton) convention,
    same as scipy.spatial.transform.Rotation.from_quat(q).as_matrix().
    """
    x, y, z, w = q[0], q[1], q[2], q[3]
    return np.array([
        [1 - 2*y*y - 2*z*z,      2*x*y - 2*w*z,      2*x*z + 2*w*y],
        [    2*x*y + 2*w*z,  1 - 2*x*x - 2*z*z,      2*y*z - 2*w*x],
        [    2*x*z - 2*w*y,      2*y*z + 2*w*x,  1 - 2*x*x - 2*y*y]])


def rebase(R0_w2c, t0_w2c, R_w2c, t_w2c):
    """Return R and t that satisfy c = R @ c0 + t, where c0 and c are the coordinates of a point in the
    camera c0 (specified by R0_w2c and t0_w2c) and the camera c (specified by R_w2c and t_w2c).
    In other words, this computes the W2C pose of camera c when the camera c0 coordinate system is used as the world.
    """
    assert R0_w2c.shape == (3, 3)
    assert R_w2c.shape == (3, 3)
    assert t0_w2c.size == 3
    assert t_w2c.size == 3

    t0_w2c = t0_w2c.reshape((3, 1))
    t_w2c = t_w2c.reshape((3, 1))

    if np.allclose(R0_w2c, R_w2c):
        R = np.eye(3)
        if np.allclose(t0_w2c, t_w2c):
            return R, np.zeros(t_w2c.shape)
    else:
        R = R_w2c @ R0_w2c.T

    return R, t_w2c - R @ t0_w2c


def rebase_all(R_w2c_Nx3x3, t_w2c_Nx3x1, *, normalize_scaling=False):
    """Transform all the poses to be in the first camera coordinate system"""

    R_est = []
    t_est = []

    Nc = R_w2c_Nx3x3.shape[0]
    assert R_w2c_Nx3x3.shape == (Nc, 3, 3), R_w2c_Nx3x3.shape
    assert t_w2c_Nx3x1.shape == (Nc, 3, 1), t_w2c_Nx3x1.shape

    for c in reversed(range(Nc)):
        Rx, tx = rebase(R_w2c_Nx3x3[0], t_w2c_Nx3x1[0], R_w2c_Nx3x3[c], t_w2c_Nx3x1[c])
        R_est.append(Rx)
        t_est.append(tx)
    R_est = np.array(R_est[::-1])
    t_est = np.array(t_est[::-1])

    if normalize_scaling:
        for c in reversed(range(Nc)):
            t_est[c] /= np.linalg.norm(t_est[1])

    return R_est, t_est


def triangulate(pt2d, P):
    """
    Triangulate a 3D point from two or more views by DLT.
    """
    N = len(pt2d)
    assert N == len(P)
    assert N >= 2

    AtA = np.zeros((4, 4))
    x = np.zeros((2, 4))
    for i in range(N):
        x[0,:] = P[i][0,:] - pt2d[i][0] * P[i][2,:]
        x[1,:] = P[i][1,:] - pt2d[i][1] * P[i][2,:]
        AtA += x.T @ x

    _, v = np.linalg.eigh(AtA)
    if np.isclose(v[3, 0], 0):
        return v[:,0]
    else:
        return v[:,0] / v[3,0]


def triangulate_Npts(pt2d_CxPx2, P_Cx3x4):
    """
    Triangulate multiple 3D points from two or more views by DLT.
    """

    assert pt2d_CxPx2.ndim == 3
    assert P_Cx3x4.ndim == 3
    Nc, Np, _ = pt2d_CxPx2.shape
    assert P_Cx3x4.shape == (Nc, 3, 4)

    # P0 - xP2
    x = P_Cx3x4[:,0,:][:,None,:] - np.einsum('ij,ik->ijk', pt2d_CxPx2[:,:,0], P_Cx3x4[:,2,:])
    # P1 - yP2
    y = P_Cx3x4[:,1,:][:,None,:] - np.einsum('ij,ik->ijk', pt2d_CxPx2[:,:,1], P_Cx3x4[:,2,:])

    Ab = np.concatenate([x, y])
    Ab = np.swapaxes(Ab, 0, 1)
    assert Ab.shape == (Np, Nc*2, 4)

    A = Ab[:,:,:3]
    b = - Ab[:,:,3]
    AtA = np.linalg.pinv(A)

    X = np.einsum('ijk,ik->ij', AtA, b)
    return X


def undistortN(A, D, camera_indices, points_2d, *, allow_unused_camera=False):
    Nc = A.shape[0]
    assert A.ndim == 3
    assert A.shape == (Nc, 3, 3)
    assert D.ndim == 2
    assert D.shape[0] == Nc
    assert len(camera_indices) == len(points_2d)

    if allow_unused_camera is False:
        assert camera_indices.max() == Nc - 1


    p_new = points_2d.copy()
    CIDs = np.unique(camera_indices)
    for c in CIDs:
        p2d = points_2d[camera_indices == c]
        p_new[camera_indices == c] = undistort_points(p2d, A[c], D[c]).reshape((-1, 2))

    return p_new


def triangulateN(A, D, P, camera_indices, point_indices, points_2d):
    Nc = A.shape[0]
    assert A.ndim == 3
    assert A.shape == (Nc, 3, 3)
    assert D.ndim == 2
    assert D.shape[0] == Nc
    assert P.ndim == 3
    assert P.shape == (Nc, 3, 4)
    pycalib.util.check_observations(camera_indices, point_indices, points_2d, allow_unused_camera=True)

    points_2d = undistortN(A, D, camera_indices, points_2d, allow_unused_camera=True)

    PIDs = np.unique(point_indices.astype(np.int32))
    Y_est = []
    PIDs_ok = []
    for pid in sorted(PIDs):
        c = camera_indices[point_indices == pid]
        x = points_2d[point_indices == pid].copy()

        if len(c) < 2:
            continue
        PIDs_ok.append(pid)

        p = []
        for i in c:
            p.append(P[i])
        p = np.array(p)
        y = triangulate(x, p)
        Y_est.append(y)

    Y_est = np.array(Y_est).T
    Y_est = Y_est[:3,:] / Y_est[3,:]

    return Y_est, PIDs_ok


def reprojection_error(pt3d, pt2d, P):
    N = len(pt2d)
    err = []
    for i in range(N):
        x = P[i] @ pt3d
        x /= x[2]
        x[0] -= pt2d[i][0]
        x[1] -= pt2d[i][1]
        err.append(x[0:2])
    return err


def excalibN(A, D, camera_indices, point_indices, points_2d):
    """Calibrate N cameras from 2D correspondences
    Args:
        A: N x 3 x 3 matrix describing the N intrinsic parameters
        D: N x (3 or 5) matrix describing the N dist coeffs
        observations: M x 4 matrix describing M 2D observations in M x [camera id, point id, u, v] format
    """
    Nc = A.shape[0]
    assert A.ndim == 3
    assert A.shape == (Nc, 3, 3)
    assert D.ndim == 2
    assert D.shape[0] == Nc

    camera_indices = camera_indices.astype(np.int32)
    point_indices = point_indices.astype(np.int32)
    pycalib.util.check_observations(camera_indices, point_indices, points_2d)

    def reproj_error(A, R, t, X, x):
        y = R @ X + t
        y[:2,:] /= y[2,:]
        return np.array([y[0,:] - x[0,:], y[1,:] - x[1,:]])

    # pairwise calibration
    Rt_pairs = dict()
    for i in range(Nc - 1):
        # pid, u, v
        pid_i = point_indices[camera_indices==i]
        p2d_i = points_2d[camera_indices==i,:]
        for j in range(i + 1, Nc):
            # pid, u, v
            pid_j = point_indices[camera_indices==j]
            p2d_j = points_2d[camera_indices==j,:]
            _, idx_i, idx_j = np.intersect1d(pid_i, pid_j, assume_unique=True, return_indices=True)
            if len(idx_i) < 8:
                continue
            xi = p2d_i[idx_i,:]
            xj = p2d_j[idx_j,:]
            R, t, _, _, x3d = excalib2(xi, xj, A[i], D[i], A[j], D[j])

            # debug
            #ei = reproj_error(A[i], np.eye(3), np.zeros((3, 1)), x3d, xi.T)
            #ej = reproj_error(A[j], R, t, x3d, xj.T)
            #e = np.sqrt(np.linalg.norm(ei)+np.linalg.norm(ej)) / len(idx_i)
            #print(f'{i}-{j} -> {e}')
            #print(- R @ t)


            Rt_pairs[i, j] = np.hstack((R, t))

    # Registration
    R, t, err_r, err_t = pose_registration(Nc, Rt_pairs)

    # Transform to make Camera0 be WCS
    R_est = []
    t_est = []

    for c in reversed(range(Nc)):
        Rx, tx = rebase(R[:3, :3], t[:3], R[3*c:3*c+3, :3], t[3*c:3*c+3])
        R_est.append(Rx)
        t_est.append(tx)
    R_est = np.array(R_est[::-1])
    t_est = np.array(t_est[::-1])

    # This estimation is up-to-scale.  So normalize by the cam1-cam2 distance.
    for c in reversed(range(Nc)):
        t_est[c] /= np.linalg.norm(t_est[1])

    # Projection matrix
    P_est = []
    for i in range(Nc):
        P_est.append(A[i] @ np.hstack((R_est[i], t_est[i])))
    P_est = np.array(P_est)

    # Triangulate 3D points
    Y_est, PIDs_ok = triangulateN(A, D, P_est, camera_indices, point_indices, points_2d)

    return R_est, t_est, Y_est.T, PIDs_ok


class Camera:
    __W2C = np.zeros((3, 4))
    __A = np.eye(3)
    __d = np.zeros(5)

    def __init__(self):
        pass

    def set_A(self, *, f=None, u0=None, v0=None, A=None):
        if f is not None:
            assert u0 is not None
            assert v0 is not None
            self.__A = np.array([[f, 0, u0], [0, f, v0], [0, 0, 1]])
        if A is not None:
            self.__A = A

    def set_d(self, *, dist_coeffs=None):
        if dist_coeffs is not None:
            self.__d = dist_coeffs

    def undistort_points(self, pt2d):
        return cv2.undistortPoints(pt2d, cameraMatrix=self.__A, distCoeffs=self.__d, P=self.__A)

    def distort_points(self, pt2d):
        # a bit tricky.
        # http://answers.opencv.org/question/148670/re-distorting-a-set-of-points-after-camera-calibration/

        # step1. **undistort** without dist & P to get normalized coord.
        n2d = cv2.undistortPoints(pt2d, cameraMatrix=self.__A, distCoeffs=None, P=None)

        # step2. get homogeneous coord
        n3d = cv2.convertPointsToHomogeneous(n2d)

        # step3. project WITH dist, and R=I, t=0
        pt2d_d = cv2.projectPoints(n3d, np.zeros(3), np.zeros(3), cameraMatrix=self.__A, distCoeffs=self.__d)[0]

        return pt2d_d



def lookat(eye, center, up):
    """
    Returns the W2C pose R, t of a camera at `eye` looking at `center`.

    The camera z axis points from `eye` to `center`, and the camera y axis is the component of
    `up` orthogonal to z.  Note that the image y axis (v) points downward in the OpenCV
    convention, so `up` appears in the lower half of the image (the image is upside down
    w.r.t. `up`).  Give -up to make `up` appear upward in the image.

    `eye`, `center`, and `up` can be (3,), (3,1), or (1,3) arrays.  `up` must not be
    parallel to `center - eye`.
    """
    eye = np.asarray(eye, dtype=np.float64).reshape((3,1))
    center = np.asarray(center, dtype=np.float64).reshape((3,1))
    up = np.asarray(up, dtype=np.float64).reshape((3,1))

    ez = center - eye
    assert np.linalg.norm(ez) > 0, 'eye and center must be different'
    ez = ez / np.linalg.norm(ez)

    ey = up
    ey = ey / np.linalg.norm(ey)

    ex = np.cross(ey.T, ez.T).reshape((3,1))
    # (if they are nearly parallel, the roll around z is numerically unstable)
    assert np.linalg.norm(ex) > 0, 'up must not be parallel to center - eye'
    ex = ex / np.linalg.norm(ex)
    
    ey = np.cross(ez.T, ex.T).reshape((3,1))
    ey = ey / np.linalg.norm(ey)
    
    t_c2w = eye
    R_c2w = np.hstack((ex, ey, ez))

    return R_c2w.T, -R_c2w.T @ t_c2w

def absolute_orientation(p, q, no_scaling=False):
    """
    Returns R, t, s satisfying q = s * R * p + t
    
    p and q must be 3xN matrices.
    """

    if no_scaling:
        st = EuclideanTransform()
    else:
        st = SimilarityTransform()

    st.estimate(p.T, q.T)
    R = st.params[:3, :3]
    t = st.params[:3, 3]
    s = np.linalg.norm(R) / np.sqrt(3)
    R = R / s
    return R, t, s

# def absolute_orientation(p, q, *, no_scaling=False):
#     """
#     Returns R, t, s satisfying q = s * R * p + t
#     
#     p and q must be 3xN matrices.
#     
#     Horn. Closed-form solution of absolute orientation using unit quaternions, JOSA 1987
#     """
# 
#     assert len(p.shape) == len(q.shape) == 2
#     assert p.shape[0] == q.shape[0] == 3
#     assert p.shape[1] == q.shape[1]
#     
#     # Centerize
#     mp = np.mean(p, axis=1)
#     mq = np.mean(q, axis=1)
#     p = p - mp[:, None]
#     q = q - mq[:, None]
#     
#     # Scale
#     if no_scaling is False:
#         s = np.sum(np.linalg.norm(q, axis=0)) / np.sum(np.linalg.norm(p, axis=0))
#     else:
#         s = 1
#     
#     # orthogonal Procrustes problem
#     u, _, vt = np.linalg.svd(q @ (s * p).T)
#     R = u @ vt
#     
#     # translation
#     t = mq - s * (R @ mp)
#     
#     return R, t, s
