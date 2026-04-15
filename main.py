"""
============================================================
  RETO AVANZADO: Planificando trabajos en grupo
  Permutation Flow Shop Scheduling Problem (PFSP)
============================================================

ALGORITMO: NEH + Taillard Acceleration + Insertion Local Search + Iterated Greedy

1. NEH con aceleración de Taillard — O(n²m)
2. Búsqueda local por reinserción — O(n²m) por pasada
3. Iterated Greedy (Ruiz & Stützle 2007) — estado del arte para PFSP
"""

import os
import sys
import time
import random
import zipfile


# =============================================================================
#  LECTURA
# =============================================================================

def read_instance(filepath):
    """
    Formato: Línea 1: n m x x x  |  Líneas 2..m+1: n tiempos por estudiante
    Retorna: n, m, T  donde T[j][i] = tiempo del trabajo i por estudiante j
    """
    with open(filepath) as f:
        lines = f.readlines()
    first = list(map(int, lines[0].split()))
    n, m = first[0], first[1]
    T = []
    for j in range(m):
        T.append(list(map(int, lines[j + 1].split())))
    return n, m, T


# =============================================================================
#  MAKESPAN
# =============================================================================

def compute_makespan(perm, T, m):
    """O(n·m). C[j] = max(C_prev[j], C[j-1]) + T[j][job]"""
    C = [0] * m
    for job in perm:
        C[0] += T[0][job]
        for j in range(1, m):
            if C[j - 1] > C[j]:
                C[j] = C[j - 1]
            C[j] += T[j][job]
    return C[m - 1]


# =============================================================================
#  ACELERACION DE TAILLARD
# =============================================================================

def best_insert_position(perm, job, T, m):
    """
    Encuentra la mejor posicion de insercion para 'job' en 'perm'.

    Precomputa forward f[r][j] y backward q[r][j]:
      f[r][j] = makespan de perm[0..r-1] en estudiante j
      q[r][j] = makespan del sub-problema (perm[r..s-1], est. j..m-1) a t=0

    Evalua cada posicion r en O(m) usando:
      g[j] = max(f[r][j], g[j-1]) + T[j][job]
      makespan(r) = max_j(g[j] + q[r][j])  <- EXACTO por descomp. de caminos

    Complejidad total: O(s*m)
    """
    s = len(perm)
    tj = [T[j][job] for j in range(m)]

    # FORWARD
    f = [[0] * m for _ in range(s + 1)]
    for r in range(s):
        ji = perm[r]
        fr, fr1 = f[r], f[r + 1]
        fr1[0] = fr[0] + T[0][ji]
        for j in range(1, m):
            v = fr[j]
            if fr1[j - 1] > v:
                v = fr1[j - 1]
            fr1[j] = v + T[j][ji]

    # BACKWARD
    q = [[0] * m for _ in range(s + 2)]
    for r in range(s - 1, -1, -1):
        ji = perm[r]
        qr1, qr = q[r + 1], q[r]
        qr[m - 1] = T[m - 1][ji] + qr1[m - 1]
        for j in range(m - 2, -1, -1):
            v = qr1[j]
            if qr[j + 1] > v:
                v = qr[j + 1]
            qr[j] = T[j][ji] + v

    # EVALUAR POSICIONES
    best_ms = 10 ** 18
    best_pos = 0
    for r in range(s + 1):
        fr, qr = f[r], q[r]
        g_prev = fr[0] + tj[0]
        ms = g_prev + qr[0]
        for j in range(1, m):
            v = fr[j]
            if g_prev > v:
                v = g_prev
            g_j = v + tj[j]
            cand = g_j + qr[j]
            if cand > ms:
                ms = cand
            g_prev = g_j
        if ms < best_ms:
            best_ms = ms
            best_pos = r

    return best_pos, best_ms


# =============================================================================
#  NEH
# =============================================================================

def neh(n, m, T):
    """
    Nawaz-Enscore-Ham 1983. Ordena por tiempo total desc, inserta greedy.
    O(n^2 * m) con aceleracion Taillard.
    """
    order = sorted(range(n), key=lambda x: -sum(T[j][x] for j in range(m)))
    perm = [order[0]]
    for k in range(1, n):
        pos, _ = best_insert_position(perm, order[k], T, m)
        perm = perm[:pos] + [order[k]] + perm[pos:]
    return perm


# =============================================================================
#  BUSQUEDA LOCAL POR REINSERCION
# =============================================================================

def insertion_local_search(perm, T, m, deadline):
    """
    Reinsercion: extrae cada trabajo y lo pone en la mejor posicion.
    Itera hasta convergencia o deadline (tiempo Unix absoluto).
    O(n^2 * m) por pasada.
    """
    best = list(perm)
    best_ms = compute_makespan(best, T, m)
    improved = True
    while improved and time.time() < deadline:
        improved = False
        for idx in range(len(best)):
            if time.time() >= deadline:
                break
            job = best[idx]
            remaining = best[:idx] + best[idx + 1:]
            pos, ms = best_insert_position(remaining, job, T, m)
            if ms < best_ms:
                best = remaining[:pos] + [job] + remaining[pos:]
                best_ms = ms
                improved = True
    return best, best_ms


# =============================================================================
#  ITERATED GREEDY
# =============================================================================

def iterated_greedy(init_perm, init_ms, n, m, T, deadline, d=None):
    """
    Ruiz & Stützle 2007 — estado del arte para PFSP.
    d = tamano de destruccion (~5-10% de n).
    Aceptacion greedy: mejora -> acepta; si no -> vuelve al mejor.
    """
    if d is None:
        d = max(2, min(n // 7, 10))

    best_perm = list(init_perm)
    best_ms = init_ms
    current_perm = list(init_perm)
    current_ms = init_ms
    ig_count = 0

    while time.time() < deadline:
        remaining_time = deadline - time.time()
        if remaining_time <= 0.05:
            break
        # Dar 50% del tiempo restante a LS en esta iteracion
        ls_deadline = time.time() + remaining_time * 0.5
        if ls_deadline > deadline:
            ls_deadline = deadline

        # DESTRUCCION
        remove_idx = set(random.sample(range(n), d))
        removed = [current_perm[i] for i in sorted(remove_idx)]
        random.shuffle(removed)
        remaining_perm = [current_perm[i] for i in range(n) if i not in remove_idx]

        # CONSTRUCCION GREEDY
        new_perm = list(remaining_perm)
        for job in removed:
            pos, _ = best_insert_position(new_perm, job, T, m)
            new_perm = new_perm[:pos] + [job] + new_perm[pos:]

        # BUSQUEDA LOCAL
        new_perm, new_ms = insertion_local_search(new_perm, T, m, ls_deadline)

        # ACTUALIZAR MEJOR GLOBAL
        if new_ms < best_ms:
            best_ms = new_ms
            best_perm = list(new_perm)

        # ACEPTACION (greedy)
        if new_ms <= current_ms:
            current_perm = list(new_perm)
            current_ms = new_ms
        else:
            current_perm = list(best_perm)
            current_ms = best_ms

        ig_count += 1

    return best_perm, best_ms, ig_count


# =============================================================================
#  SOLVER PRINCIPAL
# =============================================================================

def solve(filepath, time_budget=None):
    """Resuelve una instancia. time_budget en segundos (auto si None)."""
    t0 = time.time()
    n, m, T = read_instance(filepath)

    if time_budget is None:
        if n <= 20:    time_budget = 10
        elif n <= 50:  time_budget = 15
        elif n <= 100: time_budget = 20
        elif n <= 200: time_budget = 30
        else:          time_budget = 60

    global_deadline = t0 + time_budget

    # FASE 1: NEH
    perm = neh(n, m, T)
    neh_ms = compute_makespan(perm, T, m)
    neh_t = time.time() - t0

    # FASE 2: LS inicial (45% del presupuesto)
    ls1_deadline = t0 + time_budget * 0.45
    perm, ms = insertion_local_search(perm, T, m, ls1_deadline)
    ls_t = time.time() - t0

    # FASE 3: Iterated Greedy (resto del tiempo)
    ig_deadline = global_deadline - 0.3
    if ig_deadline > time.time():
        perm, ms, ig_iters = iterated_greedy(perm, ms, n, m, T, ig_deadline)
    else:
        ig_iters = 0

    elapsed = time.time() - t0
    return perm, ms, elapsed, {
        'n': n, 'm': m,
        'neh_ms': neh_ms,
        'neh_t': round(neh_t, 3),
        'ls_t': round(ls_t - neh_t, 3),
        'ig_iters': ig_iters,
        'total_t': round(elapsed, 3)
    }


# =============================================================================
#  MAIN
# =============================================================================

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    instances_dir = os.path.join(base_dir, "reto_2_instances")
    answers_dir = os.path.join(base_dir, "reto_2_ans")
    zip_path = os.path.join(base_dir, "reto_2_ans.zip")

    if not os.path.isdir(instances_dir):
        print(f"ERROR: No se encuentra: {instances_dir}")
        sys.exit(1)

    os.makedirs(answers_dir, exist_ok=True)

    instance_files = sorted(f for f in os.listdir(instances_dir) if f.endswith('.txt'))
    if not instance_files:
        print("ERROR: No hay ficheros .txt en instances_dir")
        sys.exit(1)

    print("=" * 82)
    print("  PFSP SOLVER — NEH + Taillard + Insertion LS + Iterated Greedy")
    print("=" * 82)
    print(f"  {'Instancia':<35} {'n':>5} {'m':>4} {'Makespan':>10} "
          f"{'NEH':>6} {'LS':>6} {'IG':>5} {'Total':>7} {'Mejora':>7}")
    print("-" * 82)

    for fname in instance_files:
        fpath = os.path.join(instances_dir, fname)
        stem = fname[:-4]
        ans_path = os.path.join(answers_dir, stem + ".ans")

        try:
            perm, ms, elapsed, info = solve(fpath)
            with open(ans_path, 'w') as f:
                f.write(' '.join(map(str, perm)))

            mejora = (info['neh_ms'] - ms) / info['neh_ms'] * 100 if info['neh_ms'] > 0 else 0
            print(f"  {stem:<35} {info['n']:>5} {info['m']:>4} {ms:>10} "
                  f"{info['neh_t']:>5.2f}s {info['ls_t']:>5.2f}s "
                  f"{info['ig_iters']:>4}x {elapsed:>6.2f}s  "
                  f"{mejora:>5.1f}%")
        except Exception as e:
            import traceback
            print(f"  {fname:<35} ERROR: {e}")
            traceback.print_exc()

    print("=" * 82)

    # ZIP
    n_zipped = 0
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for fname in instance_files:
            ans_path = os.path.join(answers_dir, fname[:-4] + ".ans")
            if os.path.exists(ans_path):
                zf.write(ans_path, fname[:-4] + ".ans")
                n_zipped += 1

    print(f"  ZIP creado: {zip_path}  ({n_zipped} ficheros .ans)")
    print("=" * 82)


# =============================================================================
#  VERIFICACION CON EL EJEMPLO DEL ENUNCIADO
# =============================================================================

def verify_example():
    """Verifica el ejemplo del enunciado y demuestra que encontramos el optimo."""
    print("\n-- VERIFICACION DEL EJEMPLO DEL ENUNCIADO --")
    T = [[3, 2, 4, 1], [7, 1, 3, 5]]
    n, m = 4, 2

    ms_enunciado = compute_makespan([2, 0, 3, 1], T, m)
    print(f"Makespan del enunciado [2,0,3,1] = {ms_enunciado}  (enunciado dice 20)")

    t0 = time.time()
    perm = neh(n, m, T)
    perm, ms = insertion_local_search(perm, T, m, t0 + 5)
    print(f"Nuestro solver: {perm}, makespan = {ms}")

    # Fuerza bruta (n=4, factible)
    from itertools import permutations
    bf_best = min(permutations(range(4)), key=lambda p: compute_makespan(list(p), T, m))
    bf_ms = compute_makespan(list(bf_best), T, m)
    print(f"Optimo (fuerza bruta): {list(bf_best)}, makespan = {bf_ms}")
    print(f"Resultado: {'OPTIMO GLOBAL' if ms == bf_ms else 'SUBOPTIMO'}")
    print()


if __name__ == "__main__":
    verify_example()
    main()