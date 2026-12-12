import numpy as np

def calc_homography_ccs(K1, K2, R12, t12, n1, d1):
    """
    Homography H that maps the pixels of camera 1 to those of camera 2 induced by a plane.

    Parameters
    ----------
    K1, K2 : ndarray
        3x3 intrinsic matrices of camera 1 and 2.
    R12, t12 : ndarray
        3x3 rotation and 3x1 translation from camera 1 to camera 2, i.e., x2 = R12 @ x1 + t12.
    n1 : ndarray
        normal vector of the plane in the camera 1 coordinate system ((3,), (3,1), or (1,3)).
    d1 : float
        Plane offset in the camera 1 coordinate system.  The plane is n1^T x1 + d1 = 0
        (note the sign of d1).  d1 must not be 0, i.e., the plane must not pass through
        the camera 1 center.

    Returns
    -------
    H : ndarray
        3x3 homography normalized as H[2,2] = 1, i.e., x2 ~ H @ x1 in homogeneous pixels.
    """
    t12 = np.asarray(t12).reshape((3,1))
    n1 = np.asarray(n1).reshape((3,1))
    d1 = np.squeeze(d1)
    H = K2 @ (R12 - (t12 @ n1.T / d1)) @ np.linalg.inv(K1)
    H = H / H[2,2]
    return H

def calc_homography_wcs(K1, R1_w2c, t1_w2c, K2, R2_w2c, t2_w2c, n, d):
    """
    Homography H that maps the pixels of camera 1 to those of camera 2 induced by a plane in WCS.

    Parameters
    ----------
    K1, K2 : ndarray
        3x3 intrinsic matrices of camera 1 and 2.
    R1_w2c, t1_w2c, R2_w2c, t2_w2c : ndarray
        W2C rotations and translations, i.e., x_c = R_w2c @ X + t_w2c.
    n : ndarray
        3-vector normal of the plane in WCS.
    d : float
        Plane offset in WCS.  The plane is n^T X + d = 0 (note the sign of d), e.g., d = -n^T X0
        for a point X0 on the plane.

    Returns
    -------
    H : ndarray
        3x3 homography normalized as H[2,2] = 1, i.e., x2 ~ H @ x1 in homogeneous pixels.
    """
    n = n.reshape((3,1))
    t1_w2c = t1_w2c.reshape((3,1))
    t2_w2c = t2_w2c.reshape((3,1))

    R12 = R2_w2c @ R1_w2c.T
    t12 = t2_w2c - R12 @ t1_w2c
    n1 = (n.T @ R1_w2c.T).T
    d1 = d - n.T @ R1_w2c.T @ t1_w2c

    return calc_homography_ccs(K1, K2, R12, t12, n1, d1)
