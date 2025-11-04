import os
import cv2

import numpy as np
import matplotlib.pyplot as plt

from skimage.metrics import structural_similarity as ssim
from ED import (
    DifferentialEvolution, DEParams,
    Vector, Dict, Tuple
)

# --------------------------
# Utilidades para el problema afín
# --------------------------
def apply_affine(I: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Aplica la transformación afín dada por params = [s1,s2,s3,s4,tx,ty] a la imagen I -> I'"""
    H, W = I.shape[:2]
    A = np.array([[params[0], params[1], params[4]],
                  [params[2], params[3], params[5]]], dtype=np.float32)
    out = cv2.warpAffine(I, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return out


def inverse_affine_warp(Iprime: np.ndarray, params: np.ndarray, out_shape: Tuple[int, int]) -> np.ndarray:
    """Aplica la inversa de la afín a I' para aproximar la imagen original."""
    H, W = out_shape
    A = np.array([[params[0], params[1], params[4]],
                  [params[2], params[3], params[5]]], dtype=np.float64)
    M = np.vstack([A, [0.0, 0.0, 1.0]])
    try:
        Minv = np.linalg.inv(M)[0:2, :].astype(np.float32)
    except np.linalg.LinAlgError:
        print("[Advertencia] Matriz afín singular durante inversa. Se usa identidad.")
        Minv = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    out = cv2.warpAffine(Iprime, Minv, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return out


def mse_color(I1: np.ndarray, I2: np.ndarray) -> float:
    diff = (I1.astype(np.float32) - I2.astype(np.float32))
    return float(np.mean(diff ** 2))


def compute_keypoint_error(I_ref: np.ndarray, I_target: np.ndarray) -> float:
    """Detecta ORB keypoints, empareja y devuelve la distancia media entre las localizaciones."""
    g1 = cv2.cvtColor(I_ref, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(I_target, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=500)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return float(max(I_ref.shape))
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(d1, d2)
    if len(matches) == 0:
        return float(max(I_ref.shape))
    dists = [np.hypot(k1[m.queryIdx].pt[0] - k2[m.trainIdx].pt[0],
                      k1[m.queryIdx].pt[1] - k2[m.trainIdx].pt[1]) for m in matches]
    return float(np.mean(dists))

# --------------------------
# Función objetivo (fitness)
# --------------------------
def make_objective(I_orig: np.ndarray, I_prime: np.ndarray,
                   weights: Dict[str, float], out_shape: Tuple[int, int]):
    H, W = out_shape
    max_diag = float(np.hypot(W, H))

    def objective(x: Vector) -> float:
        params = np.array(x, dtype=float)
        I_rec = inverse_affine_warp(I_prime, params, (H, W))
        mse_val = mse_color(I_orig, I_rec) / (255.0 ** 2)
        g_orig = cv2.cvtColor(I_orig, cv2.COLOR_BGR2GRAY)
        g_rec = cv2.cvtColor(I_rec, cv2.COLOR_BGR2GRAY)
        try:
            ssim_val = ssim(g_orig, g_rec, data_range=255)
        except Exception:
            ssim_val = 0.0
        ssim_term = 1.0 - float(ssim_val)
        kp = compute_keypoint_error(I_orig, I_rec) / max_diag

        w_mse = weights.get("mse", 0.6)
        w_ssim = weights.get("ssim", 0.3)
        w_kp = weights.get("kp", 0.1)
        score = w_mse * mse_val + w_ssim * ssim_term + w_kp * kp
        tx, ty = params[4], params[5]
        score += 1e-3 * (abs(tx) / W + abs(ty) / H)
        return float(score)

    return objective

# --------------------------
# Ejecución principal
# --------------------------
def main():
    # -------- Configuración --------
    IMAGE_PATH = "test.jpg"
    SEED = 42 # Seed para reproducir los resultados
    POP_SIZE = 60
    GENERATIONS = 300
    GT_PARAMS = np.array([0.70, 0.40, -0.50, 1.30, 20.0, -14.0], dtype=float)
    WEIGHTS = {"mse": 0.6, "ssim": 0.35, "kp": 0.05}
    F = 0.6
    CR = 0.8
    MUTATION = "rand/1"
    CROSSOVER = "bin"

    # --------------------------------------

    np.random.seed(SEED)
    if not os.path.exists(IMAGE_PATH):
        raise FileNotFoundError(f"No se encontró la imagen: {IMAGE_PATH}")

    I = cv2.imread(IMAGE_PATH, cv2.IMREAD_COLOR)
    if I is None:
        raise ValueError("No se pudo leer la imagen correctamente.")
    H, W = I.shape[:2]

    print(f"Tamaño imagen: {W}x{H}")
    print("Parámetros ground-truth:", GT_PARAMS.tolist())

    # Generar I' (imagen distorsionada)
    Iprime = apply_affine(I, GT_PARAMS)

    # Límites de búsqueda para DE
    bounds = [
        (0.5, 1.5),
        (-0.6, 0.6),
        (-0.6, 0.6),
        (0.5, 1.8),
        (-0.5 * W, 0.5 * W),
        (-0.5 * H, 0.5 * H),
    ]

    obj_fn = make_objective(I, Iprime, WEIGHTS, (H, W))

    de_params = DEParams(
        bounds=bounds,
        population_size=POP_SIZE,
        max_generations=GENERATIONS,
        mutation=MUTATION,
        crossover=CROSSOVER,
        F=F,
        CR=CR,
        rng_seed=SEED,
    )

    de = DifferentialEvolution(obj_fn, de_params)

    # Callback para imprimir progreso
    def cb_print(de_obj, gen):
        if gen % 20 == 0:
            best_v, best_f = de_obj.get_best()
            print(f"[Gen {gen}] Mejor fitness: {best_f:.6e}")

    de.generation_callbacks.append(cb_print)

    print("\nEjecutando Differential Evolution...\n")
    results = de.run()
    best_vec = results["best_solution"]
    print("\nMejor vector encontrado:", best_vec)
    print("Fitness final:", results["best_fitness"])

    # Reconstrucción
    I_rec = inverse_affine_warp(Iprime, best_vec, (H, W))

    # -------------------- Métricas --------------------
    mse_before = mse_color(I, Iprime)
    mse_after = mse_color(I, I_rec)
    ssim_before = ssim(cv2.cvtColor(I, cv2.COLOR_BGR2GRAY), cv2.cvtColor(Iprime, cv2.COLOR_BGR2GRAY), data_range=255)
    ssim_after = ssim(cv2.cvtColor(I, cv2.COLOR_BGR2GRAY), cv2.cvtColor(I_rec, cv2.COLOR_BGR2GRAY), data_range=255)
    kp_before = compute_keypoint_error(I, Iprime)
    kp_after = compute_keypoint_error(I, I_rec)

    print("\n--- Resultados ---")
    print("GT params:       ", GT_PARAMS.tolist())
    print("Estimated params:", [float(x) for x in best_vec])
    print(f"MSE before: {mse_before:.3f}   MSE after: {mse_after:.3f}")
    print(f"SSIM before: {ssim_before:.4f}   SSIM after: {ssim_after:.4f}")
    print(f"KP error before: {kp_before:.3f}   after: {kp_after:.3f}")

    # -------------------- Visualización --------------------
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    axes[0].imshow(cv2.cvtColor(I, cv2.COLOR_BGR2RGB)); axes[0].set_title("Original I"); axes[0].axis("off")
    axes[1].imshow(cv2.cvtColor(Iprime, cv2.COLOR_BGR2RGB)); axes[1].set_title("Distorsión I'"); axes[1].axis("off")
    axes[2].imshow(cv2.cvtColor(I_rec, cv2.COLOR_BGR2RGB)); axes[2].set_title("Reconstruida I~"); axes[2].axis("off")
    diff = np.mean(np.abs(I.astype(np.float32) - I_rec.astype(np.float32)), axis=2)
    im = axes[3].imshow(diff, cmap="inferno"); axes[3].set_title("Error medio por píxel"); axes[3].axis("off")
    plt.colorbar(im, ax=axes[3], fraction=0.046)
    plt.suptitle("Comparación: original / distorsión / reconstrucción / error")
    plt.tight_layout()
    plt.savefig("result.png")
    plt.show()

    # Graficar evolución del fitness
    de.plot_history("Evolución del fitness (DE)")

if __name__ == "__main__":
    main()