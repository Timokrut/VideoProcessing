from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

WIDTH = 320
HEIGHT = 240
AMOUNT_OF_FRAMES = 125
BLOCK_SIZE = 16
SEARCH_RADIUS = 4
NOISE_LEVELS = [0.002, 0.005, 0.01, 0.02, 0.04]
BASE_PATH = Path(__file__).resolve().parent


def read_coordinates(filename):
    lines = (BASE_PATH / "results" / filename).read_text().splitlines()
    coordinates = []
    for line in lines:
        line = line.replace("(", "").replace(")", "")
        coordinates.append([int(value) for value in line.split(",")])
    return np.array(coordinates, dtype=np.int32)


def read_y_frames(noise):
    path = BASE_PATH / "results" / f"NOISE_{noise}" / "video_yuv420p.yuv"
    raw = np.fromfile(path, dtype=np.uint8)
    # В кадре YUV420p сначала идёт Y, затем Cb и Cr. Берём только Y.
    frames = raw.reshape(AMOUNT_OF_FRAMES, WIDTH * HEIGHT * 3 // 2)
    return frames[:, : WIDTH * HEIGHT].reshape(AMOUNT_OF_FRAMES, HEIGHT, WIDTH) # (№кадра, Y, X)


def find_motion(previous, current, x, y):
    # Блок из предыдущего кадра ищем рядом с (x, y) в текущем кадре.
    block = previous[y : y + BLOCK_SIZE, x : x + BLOCK_SIZE].astype(np.int16)
    best_sad = float("inf")
    best_dx, best_dy = 0, 0

    for dy in range(-SEARCH_RADIUS, SEARCH_RADIUS + 1):
        for dx in range(-SEARCH_RADIUS, SEARCH_RADIUS + 1):
            next_x, next_y = x + dx, y + dy
            if next_x < 0 or next_y < 0:
                continue
            if next_x + BLOCK_SIZE > WIDTH or next_y + BLOCK_SIZE > HEIGHT:
                continue

            candidate = current[
                next_y : next_y + BLOCK_SIZE, next_x : next_x + BLOCK_SIZE
            ].astype(np.int16)
            sad = np.abs(block - candidate).sum()
            # При равном SAD выбираем более короткое смещение.
            if sad < best_sad or (
                sad == best_sad and dx**2 + dy**2 < best_dx**2 + best_dy**2
            ):
                best_sad = sad
                best_dx, best_dy = dx, dy

    return best_dx, best_dy


def main():
    circle_one = read_coordinates("coordinates_circle_one.txt")
    circle_two = read_coordinates("coordinates_circle_two.txt")
    square = read_coordinates("coordinates_sqare.txt").reshape(AMOUNT_OF_FRAMES, 2, 2)
    # Квадрат сохранён двумя углами, поэтому его центр — их среднее.
    centers = np.stack([circle_one, circle_two, square.mean(axis=1)], axis=1)

    output_path = BASE_PATH / "results" / "stage3"
    output_path.mkdir(parents=True, exist_ok=True)
    mse_values = []
    table = []

    for noise in NOISE_LEVELS:
        print(f"Шум {noise * 100:g}%:")
        frames = read_y_frames(noise)
        errors = []

        for frame in range(AMOUNT_OF_FRAMES - 1):
            # Маска нужна только для отбора блоков и проверки ответа.
            mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
            cv2.circle(mask, tuple(circle_one[frame]), 18, 1, -1)
            cv2.circle(mask, tuple(circle_two[frame]), 22, 2, -1)
            cv2.rectangle(mask, tuple(square[frame, 0]), tuple(square[frame, 1]), 3, -1)

            for y in range(0, HEIGHT, BLOCK_SIZE):
                for x in range(0, WIDTH, BLOCK_SIZE):
                    # Блок относим к фигуре по его центральному пикселю.
                    object_id = int(mask[y + BLOCK_SIZE // 2, x + BLOCK_SIZE // 2])
                    if object_id == 0:
                        continue  # Фоновые блоки не включаем в ошибку.

                    dx, dy = find_motion(frames[frame], frames[frame + 1], x, y)
                    # Истинное движение — разность сохранённых центров.
                    dx_true, dy_true = (
                        centers[frame + 1, object_id - 1]
                        - centers[frame, object_id - 1]
                    )
                    errors.append((dx - dx_true) ** 2 + (dy - dy_true) ** 2)

        # MSE — средний квадрат длины ошибки вектора движения.
        mse = np.mean(errors)
        mse_values.append(mse)
        table.append([noise * 100, mse, np.sqrt(mse), len(errors)])
        print(f"  MSE={mse:.4f}; RMSE={np.sqrt(mse):.4f}; блоков={len(errors)}")

    np.savetxt(
        output_path / "errors.txt",
        table,
        fmt="%.6f",
        header="noise_percent MSE_px2 RMSE_px block_count",
    )
    plt.plot(np.array(NOISE_LEVELS) * 100, mse_values, "o-")
    plt.xlabel("Доля импульсного шума, %")
    plt.ylabel("MSE, пиксель²")
    plt.title("Ошибка блочной оценки движения по SAD")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path / "mse_vs_noise.png", dpi=150)
    plt.close()
    print(f"Результаты: {output_path}")


if __name__ == "__main__":
    main()
