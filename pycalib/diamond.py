import cv2
import numpy as np

def _detect_diamonds(gray, aruco_dict, square_length, marker_length, verbose):
    if hasattr(cv2.aruco, 'detectMarkers') and hasattr(cv2.aruco, 'detectCharucoDiamond'):
        # OpenCV < 4.7 (legacy API)
        detected_corners, detected_ids, rejectedImgPoints = cv2.aruco.detectMarkers(gray, aruco_dict)
        if detected_ids is None:
            if verbose>0: print('Aruco markers are not found')
            return None, None
        if len(detected_ids) < 4:
            if verbose>0: print(f'Four Aruco markers are not found. Detected IDs are: {detected_ids.flatten()}')
            return None, None
        return cv2.aruco.detectCharucoDiamond(gray, detected_corners, detected_ids, square_length / marker_length)

    # OpenCV >= 4.7 (the legacy functions were removed in OpenCV 5)
    board = cv2.aruco.CharucoBoard((3, 3), square_length, marker_length, aruco_dict)
    detector = cv2.aruco.CharucoDetector(board)
    detected_diamond_corners, detected_diamond_ids, detected_corners, detected_ids = detector.detectDiamonds(gray)
    if detected_ids is None or len(detected_ids) < 4:
        if verbose>0: print('Four Aruco markers are not found')
    if detected_diamond_ids is not None:
        # ids can be (N, 4) depending on the OpenCV version.  Use (N, 1, 4) as the legacy API.
        detected_diamond_ids = np.asarray(detected_diamond_ids).reshape((-1, 1, 4))
    return detected_diamond_corners, detected_diamond_ids

def detect_charuco_diamond(gray, aruco_dict, square_length, marker_length, target_diamond_ids, *, verbose=0):
    # detect Aruco diamonds
    detected_diamond_corners, detected_diamond_ids = _detect_diamonds(gray, aruco_dict, square_length, marker_length, verbose)
    if detected_diamond_ids is None:
        if verbose>0: print('Diamond markers are not found')
        return None, None

    # check if the detected one is the target
    target_diamond_ids = np.array(target_diamond_ids).reshape((-1, 1, 4)) # detectCharucoDiamond returns (N, 1, 4) array
    ret_corners = []
    ret_ids = []
    for tdi in target_diamond_ids:
        found = False
        for ddc, ddi in zip(detected_diamond_corners, detected_diamond_ids):
            if np.array_equal(tdi, ddi):
                ret_corners.append(ddc)
                ret_ids.append(ddi)
                found = True
                break
        if not found:
            if verbose>0: print(f'Diamond {tdi.flatten()} not found')
            return None, None

    return np.array(ret_corners), np.array(ret_ids)


