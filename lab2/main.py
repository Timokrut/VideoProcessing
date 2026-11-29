from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LAB_DIR = Path(__file__).resolve().parent
DATA_DIR = LAB_DIR / "variant11"

# Диапазоны оттенков в HSV OpenCV. Красный находится у обоих концов шкалы.
MAGENTA = ((140, 165),)
MARKER_HUES = {
    "Зелёный": ((45, 80),),
    "Красный": ((0, 10), (170, 179)),
    "Синий": ((95, 130),),
}


def marker_center(hsv, hue_ranges):
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in hue_ranges:
        mask |= cv2.inRange(hsv, (lower, 100, 80), (upper, 255, 255))

    moments = cv2.moments(mask, binaryImage=True)
    area = moments["m00"]
    if area == 0:
        raise ValueError(f"Маркер не найден: диапазоны H {hue_ranges}")
    return np.array([moments["m10"] / area, moments["m01"] / area])


def board_corners(image, hsv, pattern_size):
    cols, rows = pattern_size
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags=flags)
    if not found:
        raise ValueError("Внутренние углы доски не найдены")

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
    grid = corners.reshape(rows, cols, 2)

    # Начало координат доски расположено у пурпурной точки.
    origin = marker_center(hsv, MAGENTA)
    row, col = min(
        ((0, 0), (0, cols - 1), (rows - 1, 0), (rows - 1, cols - 1)),
        key=lambda index: np.linalg.norm(grid[index] - origin),
    )
    if row != 0:
        grid = grid[::-1, :, :]
    if col != 0:
        grid = grid[:, ::-1, :]

    return np.ascontiguousarray(grid.reshape(-1, 2))


def calibrate_camera(camera, object_points, pattern_size):
    image_points = []
    paths = sorted(DATA_DIR.glob(f"camera{camera}_snapshot_*.png"))
    for path in paths:
        image = cv2.imread(str(path))
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        image_points.append(board_corners(image, hsv, pattern_size))

    image_size = (image.shape[1], image.shape[0])
    counts = range(2, len(image_points) + 1)
    errors = []
    for count in counts:
        rms, matrix, distortion, _, _ = cv2.calibrateCamera(
            [object_points] * count, image_points[:count], image_size, None, None
        )
        errors.append(rms)

    print(f"Камера {camera}, снимков: {len(image_points)}, RMS: {rms:.6f} пикс.")
    print("Матрица внутренних параметров K:")
    print(matrix)
    print("Коэффициенты дисторсии (k1, k2, p1, p2, k3):")
    print(distortion.ravel())
    return matrix, distortion, counts, errors


def scene_projection(camera, object_points, pattern_size, matrix, distortion):
    image = cv2.imread(str(DATA_DIR / f"scene_{camera}.png"))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    corners = board_corners(image, hsv, pattern_size)
    found, rvec, tvec = cv2.solvePnP(object_points, corners, matrix, distortion)
    if not found:
        raise ValueError(f"Поза камеры {camera} не найдена")

    rotation, _ = cv2.Rodrigues(rvec)
    center = -rotation.T @ tvec
    print(f"Положение камеры {camera} (мм): {center.ravel()}")
    print(f"Матрица поворота R камеры {camera}:")
    print(rotation)

    projection = matrix @ np.hstack((rotation, tvec))
    pixels = np.array([marker_center(hsv, hues) for hues in MARKER_HUES.values()])
    # Оставляем координаты в пикселях, чтобы использовать матрицу K[R | t].
    corrected = cv2.undistortPoints(pixels, matrix, distortion, P=matrix)
    return projection, corrected.reshape(-1, 2).T


def main():
    np.set_printoptions(precision=6, suppress=True)
    object_points = np.loadtxt(
        DATA_DIR / "board_points.csv",
        delimiter=",",
        skiprows=1,
        usecols=(1, 2, 3),
        dtype=np.float32,
    )
    cols = np.unique(object_points[:, 0]).size
    rows = np.unique(object_points[:, 1]).size
    pattern_size = (cols, rows)

    fig, ax = plt.subplots(figsize=(7, 4))
    projections = []
    observations = []
    for camera in ("A", "B"):
        matrix, distortion, counts, errors = calibrate_camera(
            camera, object_points, pattern_size
        )
        ax.plot(counts, errors, marker="o", label=f"Камера {camera}")

        projection, pixels = scene_projection(
            camera, object_points, pattern_size, matrix, distortion
        )
        projections.append(projection)
        observations.append(pixels)

    ax.set_xlabel("Количество снимков")
    ax.set_ylabel("Репроекционная ошибка RMS, пикс.")
    ax.set_xticks(counts)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(LAB_DIR / "rms.png", dpi=180)
    plt.close(fig)

    homogeneous = cv2.triangulatePoints(*projections, *observations)
    world_points = (homogeneous[:3] / homogeneous[3]).T
    print("Координаты маркеров (X, Y, Z), мм:")
    for color, point in zip(MARKER_HUES, world_points):
        print(f"{color}: {point}")


if __name__ == "__main__":
    main()
