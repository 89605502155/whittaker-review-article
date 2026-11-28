"""Локальная проверка потокового сглаживания Уиттекера с весами по давности и выбором λ по GCV.

Запуск из папки со скриптом:
    python stream_gcv_check.py > stream_gcv_results.txt

Синтетика: ступень высоты 2 при t = 600, шум AR(1) с φ = 0,3 и инновациями с σ = 1,
10 % отсчётов пропущено (вес 0), 1 % отсчётов содержит выброс +8 (робастность не вводится).
Окно N = 300 точек, ряд T = 1200 точек, 5 реализаций (зёрна 0–4). Оценка берётся на конце окна,
то есть в том месте, где система управления принимает решение в реальном времени.

Варианты:
  classic      единичные веса (c ≡ 1), λ по GCV на окне;
  age_0.1      веса по давности c(τ) = max(τ, 0,1), λ по GCV на окне (предлагаемая поправка);
  age_pinned   веса по давности c(τ) = max(τ, 1e-3), то есть свежая точка почти закреплена (вариант из текста).
τ = 0 для самой свежей точки окна и τ = 1 для самой старой. Штраф за отклонение точки i равен w_i / c_i.

Ограничения: окно 300 точек (в библиотеке 1600), след матрицы H считается плотно (np.linalg),
времена замерены для ленточного решения solve_banded; ленточного вычисления следа здесь нет.
"""
import argparse
import time
import numpy as np
from scipy.linalg import solve_banded

N = 300          # длина окна
T = 1200         # длина ряда
SEEDS = range(5)
STEP_T = 600
LEVEL = 2.0
PHI = 0.3
MISS = 0.10
OUT_P = 0.01
OUT_A = 8.0
RECOMP = 25      # пересчёт λ по GCV каждые RECOMP отсчётов
LAM_GRID = np.logspace(-2, 5, 29)

D2 = np.diff(np.eye(N), n=2, axis=0)
K = D2.T @ D2    # пятидиагональная матрица DᵀD


def band_of(A, u=2, l=2):
    n = A.shape[0]
    ab = np.zeros((u + l + 1, n))
    for k in range(-l, u + 1):
        dg = np.diagonal(A, k)
        if k >= 0:
            ab[u - k, k:] = dg
        else:
            ab[u - k, :n + k] = dg
    return ab


BK = band_of(K)


def fit_fixed(v, y, lam):
    """Решение (V + λ DᵀD) z = V y ленточной факторизацией."""
    ab = lam * BK
    ab[2] = ab[2] + v
    return solve_banded((2, 2), ab, v * y)


def gcv_choose(v, y):
    """GCV по доступным точкам. При пропуске h_ii = 0, поэтому полный след равен сумме диагонали I_+."""
    present = v > 0
    nn = np.count_nonzero(present)
    V = np.diag(v)
    best_lam, best_g = LAM_GRID[0], np.inf
    for lam in LAM_GRID:
        H = np.linalg.solve(V + lam * K, V)
        tr = np.trace(H)
        if nn - tr <= 1e-6:
            continue
        r = (y - H @ y)[present]
        g = nn * np.sum(r ** 2) / (nn - tr) ** 2
        if g < best_g:
            best_g, best_lam = g, lam
    return best_lam


def simulate(seed):
    rng = np.random.default_rng(seed)
    level = LEVEL * (np.arange(T) >= STEP_T)
    e = np.zeros(T)
    eps = rng.normal(0.0, 1.0, T)
    for t in range(1, T):
        e[t] = PHI * e[t - 1] + eps[t]
    y = level + e
    spikes = rng.random(T) < OUT_P
    y = y + OUT_A * spikes
    w = (rng.random(T) >= MISS).astype(float)
    return level, y, w


def run(method, y, w, cmin):
    z_end = np.full(T, np.nan)
    tau = (N - 1 - np.arange(N)) / (N - 1)
    c = np.ones(N) if method == "classic" else np.maximum(tau, cmin)
    lam = None
    lams = []
    fit_time = 0.0
    n_fit = 0
    for t in range(N - 1, T):
        s = t - N + 1
        yw = y[s:t + 1]
        ww = w[s:t + 1]
        v = ww / c
        if lam is None or (t - (N - 1)) % RECOMP == 0:
            lam = gcv_choose(v, yw)
            lams.append(lam)
        tic = time.perf_counter()
        z = fit_fixed(v, yw, lam)
        fit_time += time.perf_counter() - tic
        n_fit += 1
        z_end[t] = z[-1]
    return z_end, fit_time / n_fit * 1e6, float(np.median(lams))


METHODS = [("classic", "classic", 1.0), ("age_0.1", "age", 0.1), ("age_pinned", "age", 1e-3)]


def configure(window=None, length=None, seeds=None, step=None, phi=None, miss=None,
              outlier_rate=None, outlier_size=None, step_time=None, recompute=None):
    """Задать параметры сценария; не указанные остаются прежними (по умолчанию как в тексте статьи)."""
    global N, T, SEEDS, LEVEL, PHI, MISS, OUT_P, OUT_A, STEP_T, RECOMP, D2, K, BK
    if window is not None:
        N = window
    if length is not None:
        T = length
    if seeds is not None:
        SEEDS = range(seeds)
    if step is not None:
        LEVEL = step
    if phi is not None:
        PHI = phi
    if miss is not None:
        MISS = miss
    if outlier_rate is not None:
        OUT_P = outlier_rate
    if outlier_size is not None:
        OUT_A = outlier_size
    if step_time is not None:
        STEP_T = step_time
    if recompute is not None:
        RECOMP = recompute
    D2 = np.diff(np.eye(N), n=2, axis=0)
    K = D2.T @ D2
    BK = band_of(K)


def parse_and_configure(argv=None):
    """Разобрать аргументы командной строки (значения по умолчанию совпадают с текстом статьи)."""
    ap = argparse.ArgumentParser(description="Потоковое сглаживание Уиттекера, синтетический сценарий")
    ap.add_argument("--window", type=int, default=N, help="длина окна, точек (по умолчанию 300)")
    ap.add_argument("--length", type=int, default=T, help="длина ряда, точек (по умолчанию 1200)")
    ap.add_argument("--seeds", type=int, default=len(list(SEEDS)), help="число реализаций (по умолчанию 5)")
    ap.add_argument("--step", type=float, default=LEVEL, help="высота ступени (по умолчанию 2)")
    ap.add_argument("--step-time", type=int, default=STEP_T, help="момент ступени, отсчёт (по умолчанию 600)")
    ap.add_argument("--phi", type=float, default=PHI, help="коэффициент AR(1) шума (по умолчанию 0,3)")
    ap.add_argument("--miss", type=float, default=MISS, help="доля пропусков (по умолчанию 0,1)")
    ap.add_argument("--outlier-rate", type=float, default=OUT_P, help="доля выбросов (по умолчанию 0,01)")
    ap.add_argument("--outlier-size", type=float, default=OUT_A, help="величина выброса (по умолчанию 8)")
    ap.add_argument("--recompute", type=int, default=RECOMP, help="пересчёт λ каждые отсчётов (по умолчанию 25)")
    a = ap.parse_args(argv)
    configure(window=a.window, length=a.length, seeds=a.seeds, step=a.step, phi=a.phi, miss=a.miss,
              outlier_rate=a.outlier_rate, outlier_size=a.outlier_size, step_time=a.step_time,
              recompute=a.recompute)
    return a


def main():
    parse_and_configure()
    res = {name: {"pre": [], "post": [], "delay": [], "us": [], "lam": []} for name, _, _ in METHODS}
    for seed in SEEDS:
        level, y, w = simulate(seed)
        for name, kind, cmin in METHODS:
            z_end, us, lam_med = run(kind, y, w, cmin)
            idx = np.arange(N - 1, T)
            err = z_end[idx] - level[idx]
            pre = idx[idx < STEP_T]
            post = idx[idx >= STEP_T + N]
            res[name]["pre"].append(np.sqrt(np.mean((z_end[pre] - level[pre]) ** 2)))
            res[name]["post"].append(np.sqrt(np.mean((z_end[post] - level[post]) ** 2)))
            hit = np.where((np.arange(T) >= STEP_T) & (z_end >= 0.9 * LEVEL))[0]
            res[name]["delay"].append(float(hit[0] - STEP_T) if hit.size else np.nan)
            res[name]["us"].append(us)
            res[name]["lam"].append(lam_med)
    print(f"N={N} T={T} seeds={len(list(SEEDS))} step={LEVEL} at t={STEP_T} phi={PHI} miss={MISS} outliers={OUT_P}x{OUT_A}")
    print("method | RMSE конец окна до ступени | RMSE после ступени | задержка до 90% ступени (медиана, точки) | не достигнуто, реализаций | время fit (мкс) | медиана λ")
    for name, _, _ in METHODS:
        r = res[name]
        d = np.array(r["delay"])
        reached = d[~np.isnan(d)]
        print(f"{name} | {np.mean(r['pre']):.3f} (±{np.std(r['pre']):.3f}) | {np.mean(r['post']):.3f} (±{np.std(r['post']):.3f}) | "
              f"{(np.median(reached) if reached.size else float('nan')):.0f} | {int(np.sum(np.isnan(d)))} | "
              f"{np.mean(r['us']):.1f} | {np.median(r['lam']):.3g}")


if __name__ == "__main__":
    main()
