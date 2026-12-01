import csv
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np

# constants
BASE_PATH = Path(__file__).resolve().parent
PATH_TO_DATA = BASE_PATH / "variant11"
PATH_TO_BOARD_POINTS = PATH_TO_DATA / "board_points.csv"
RESULTS_FOLDER = BASE_PATH / "results"

RESULTS_FOLDER.mkdir(exist_ok=True)

# image properties
HEIGHT = 480
WIDTH = 640

# reading board_points.csv
board_points: list[dict[str, int | float]] = list()

with PATH_TO_BOARD_POINTS.open(encoding="utf-8-sig", newline="") as file:
    for row in csv.DictReader(file):
        point: dict[str, int | float] = {
            "point_index": int(row["point_index"]),
            "X_mm": float(row["X_mm"]),
            "Y_mm": float(row["Y_mm"]),
            "Z_mm": float(row["Z_mm"]),
        }
        board_points.append(point)


def get_inner_corner_coordinates(filename):
    # inner corners
    image = cv2.imread(PATH_TO_DATA / filename, cv2.IMREAD_COLOR)

    if image is None:
        raise FileNotFoundError()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    pattern_size = (9, 6)
    # ADAPTIVE_THRESH - выбирает порог чёрного и белого по локальной яркости.
    # Это помогает выделить клетки, когда доска освещена неравномерно.

    # NORMALIZE_IMGAGE - выравнивает гистограмму яркости перед пороговой обработкой
    # чтобы сделать контраст более выраженным
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE

    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags=flags)

    # уточняем субпиксельную позицию углов
    if found:
        stop_criteria = (
            cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS,
            30,
            0.001,
        )  # макс итераций - 30, # мин сдвиг - 0.001px

        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), stop_criteria)
        # spot_points(corners, RESULTS_FOLDER / str(filename.name).replace(".", "_pre.", 1))

        ordered_corn = order_corners(corners, image)
        # spot_points(ordered_corn, RESULTS_FOLDER / str(filename.name).replace(".", "_post.", 1))
        return ordered_corn
    return None


def spot_points(corners, fname):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(corners[:, 0], corners[:, 1], s=14)

    for index, (x, y) in enumerate(corners):
        ax.annotate(str(index), (x, y), xytext=(5, 4), textcoords="offset points")

    ax.set(xlabel="x, px", ylabel="y, px", aspect="equal")
    ax.invert_yaxis()
    fig.tight_layout()
    plt.savefig(RESULTS_FOLDER / fname)
    plt.close()


def order_corners(corners, image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (135, 100, 80), (170, 255, 255))

    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] == 0:
        raise ValueError("not found")

    # m00 - количество выделенных пикселей
    # m10 - сумма координат по x
    # m01 - сумма координат по y
    marker = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])  # центр

    grid = corners.reshape(6, 9, 2)
    variants = (
        grid,
        grid[:, ::-1],  # развернуть столбцы
        grid[::-1],  # развернуть ряды
        grid[::-1, ::-1],  # развернуть обе оси
    )

    ordered = min(
        variants,
        key=lambda variant: np.linalg.norm(variant[0, 0] - marker),
    )

    return ordered.reshape(-1, 2)


def find_color_centers(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    masks = {
        "red": (
            cv2.inRange(hsv, (0, 100, 80), (10, 255, 255))
            | cv2.inRange(hsv, (170, 100, 80), (179, 255, 255))
        ),
        "green": cv2.inRange(hsv, (35, 100, 80), (85, 255, 255)),
        "blue": cv2.inRange(hsv, (90, 100, 80), (135, 255, 255)),
    }

    centers = {}
    for color, mask in masks.items():
        m = cv2.moments(mask, binaryImage=True)
        if m["m00"] == 0:
            raise ValueError(f"Маркер {color} не найден")
        centers[color] = (m["m10"] / m["m00"], m["m01"] / m["m00"])

    return centers


if __name__ == "__main__":
    # координаты внутренних углов
    cam_A_inner_corners_coordinates: list[Any] = list()
    cam_B_inner_corners_coordinates: list[Any] = list()

    for i in range(9):
        cam_A_inner_corners_coordinates.append(
            get_inner_corner_coordinates(
                PATH_TO_DATA / f"cameraA_snapshot_0{i + 1}.png"
            )
        )

        cam_B_inner_corners_coordinates.append(
            get_inner_corner_coordinates(
                PATH_TO_DATA / f"cameraB_snapshot_0{i + 1}.png"
            )
        )

    # переводим board_points в формат (X, Y, Z)
    board_xyz = np.array(
        [(point["X_mm"], point["Y_mm"], point["Z_mm"]) for point in board_points]
    )

    # Калибровка
    calibration: dict[str, tuple] = {}
    rms_by_camera: dict[str, list[float]] = {}
    base = (
        ("A", cam_A_inner_corners_coordinates),
        ("B", cam_B_inner_corners_coordinates),
    )

    for camera, corners_by_frame in base:
        image_points = []
        for corners in corners_by_frame:
            image_points.append(corners)

        object_points = [board_xyz] * len(image_points)

        counts = range(2, len(image_points) + 1)
        errors = []

        for count in counts:
            rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
                object_points[:count], image_points[:count], (WIDTH, HEIGHT), None, None
            )
            errors.append(rms)

        calibration[camera] = (rms, K, dist, rvecs, tvecs)
        rms_by_camera[camera] = errors

        print(f"Камера {camera}, RMS = {rms:.6f} px")
        print("Матрица камеры:")
        print(K)
        print("Коэффициенты дисторсии (k1, k2, p1, p2, k3):")
        print(dist.ravel())

    counts = range(2, len(rms_by_camera["A"]) + 2)
    fig, ax = plt.subplots(figsize=(7, 4))

    for camera, style in (("A", "o-"), ("B", "s--")):
        ax.plot(counts, rms_by_camera[camera], style, label=f"Камера {camera}")

    ax.set(
        xlabel="Количество снимков",
        ylabel="Репроекционная ошибка RMS, пиксели",
        xticks=list(counts),
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_FOLDER / "reprojection_rms.png", dpi=180)
    plt.close(fig)

    # находим углы доски на сценах A/B
    scene_poses = {}

    for camera in ("A", "B"):
        filename = f"scene_{camera}.png"
        corners = get_inner_corner_coordinates(filename)

        _, K, dist, _, _ = calibration[camera]

        ok, rvec, tvec = cv2.solvePnP(board_xyz, corners, K, dist)

        if not ok:
            raise RuntimeError()

        R, _ = cv2.Rodrigues(rvec)
        scene_poses[camera] = (R, tvec)

        print(filename)
        print("Вектор поворота:")
        print(rvec.ravel())
        print("Вектор смещения, мм:")
        print(tvec.ravel())

    colors = ("red", "green", "blue")
    projection_matrices = {}
    corrected_points = {}

    for camera in ("A", "B"):
        path = PATH_TO_DATA / f"scene_{camera}.png"
        image = cv2.imread(path)
        if image is None:
            raise FileNotFoundError()

        centers = find_color_centers(image)
        pixels = np.array([centers[color] for color in colors], dtype=np.float64)

        _, K, dist, _, _ = calibration[camera]
        R, tvec = scene_poses[camera]

        projection_matrices[camera] = K @ np.hstack((R, tvec))
        corrected_points[camera] = (
            cv2.undistortPoints(pixels.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2).T
        )

        print(f"P_{camera} = \n{projection_matrices[camera]}")

    points_4d = cv2.triangulatePoints(
        projection_matrices["A"],
        projection_matrices["B"],
        corrected_points["A"],
        corrected_points["B"],
    )

    points_3d = (points_4d[:3] / points_4d[3]).T

    for color, (x, y, z) in zip(colors, points_3d):
        print(f"{color}: X={x} Y={y} Z={z} мм")
