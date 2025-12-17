# -*- coding: utf-8 -*-
"""
SEI-ISOMAP vs ISOMAP vs PCA vs LLE vs Laplacian Eigenmaps
em múltiplos datasets (fetch_openml) com carregamento robusto, fallback do LLE
e geração de imagens (.png) dos embeddings.

+ Proteções:
  - subamostragem p/ datasets grandes (evita travar / OOM)
  - distance_corr sem matriz NxN (evita pdist gigante)
  - silhouette com amostragem
  - n_neighbors ajustado automaticamente
"""

import warnings
warnings.simplefilter(action="ignore")

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.manifold import trustworthiness, Isomap, LocallyLinearEmbedding, SpectralEmbedding
from sklearn.metrics import silhouette_score
from sklearn.impute import SimpleImputer

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr
from sklearn.metrics import pairwise_distances

# =========================
#   HIPERPARÂMETROS GERAIS
# =========================
EMBED_TRAIN = 2

DIFF_GAMMA  = 1.0

N_NEIGHBORS_GRAPH = 10
N_NEIGHBORS_TRUST = 10

# plots
PLOT_MAX_POINTS = 5000
PLOT_DPI = 200

MAX_SAMPLES_RUN = 600     # 500–800 costuma ser OK
DIFF_STEPS      = 3       # 3 ou 4 (4 já pesa mais)
PAIR_SAMPLES    = 5000
SIL_SAMPLE_MAX  = 600


# =========================
#   DIRETÓRIO DE SAÍDA
# =========================
OUT_DIR = r"C:/Users/andre.brito/Documents/TESE"
os.makedirs(OUT_DIR, exist_ok=True)
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


# =========================
#     SEI-ISOMAP
# =========================
def classical_mds_from_dist(D, n_components=2):
    D2 = D**2
    N = D.shape[0]
    J = np.eye(N) - np.ones((N, N)) / N
    B = -0.5 * J @ D2 @ J
    vals, vecs = np.linalg.eigh(B)
    idx = np.argsort(vals)[::-1]
    vals = np.clip(vals[idx], 0, None)
    vecs = vecs[:, idx]
    L = np.diag(np.sqrt(vals[:n_components] + 1e-12))
    V = vecs[:, :n_components]
    return V @ L


def build_sei_graph(X, y, n_neighbors=10, alpha_same=-0.1, alpha_diff=1.0):
    N = X.shape[0]
    nbrs = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(X)
    dist, idx = nbrs.kneighbors(X)

    rows_c, cols_c, data_c = [], [], []
    rows_a, cols_a, data_a = [], [], []

    for i in range(N):
        for k in range(1, n_neighbors + 1):
            j = idx[i, k]
            base = float(dist[i, k])

            if y is not None:
                custo = base + (alpha_same if y[i] == y[j] else alpha_diff)
            else:
                custo = base

            custo = float(max(custo, 0.0))
            aij = float(np.exp(-DIFF_GAMMA * custo))

            rows_c += [i, j]; cols_c += [j, i]; data_c += [custo, custo]
            rows_a += [i, j]; cols_a += [j, i]; data_a += [aij, aij]

    C = csr_matrix((data_c, (rows_c, cols_c)), shape=(N, N))
    A = csr_matrix((data_a, (rows_a, cols_a)), shape=(N, N))
    return C, A


def diffusion_distance_from_affinity(A, steps=8):
    row_sum = np.array(A.sum(axis=1)).ravel() + 1e-12
    D_inv = 1.0 / row_sum
    P = A.multiply(D_inv[:, None])

    Pt = P.copy()
    for _ in range(steps - 1):
        Pt = Pt @ P

    Pt_dense = Pt.toarray().astype(np.float32)  # acelera e reduz RAM
    D = pairwise_distances(Pt_dense, metric="euclidean", n_jobs=-1)
    return D



def sei_isomap(
    X, y=None, n_neighbors=10, alpha_same=-0.1, alpha_diff=1.0,
    n_components=2, distance_mode="stochastic", steps=8
):
    C, A = build_sei_graph(
        X, y, n_neighbors=n_neighbors, alpha_same=alpha_same, alpha_diff=alpha_diff
    )
    if distance_mode == "geodesic":
        D = shortest_path(C, directed=False, unweighted=False)
    else:
        D = diffusion_distance_from_affinity(A, steps=steps)

    Y = classical_mds_from_dist(D, n_components=n_components)
    return Y, D


# =========================
#   MÉTRICAS / UTILIDADES
# =========================
def _pairwise_corr_from_pairs(X, emb, sample_pairs=20000, random_state=0, Dref=None):
    """Corr entre distâncias no espaço original e no embedding, sem NxN.
       Se Dref (NxN) for dado, usa Dref[i,j]; senão usa dist euclidiana em X.
    """
    rng = np.random.default_rng(random_state)
    N = X.shape[0]
    if N < 2:
        return np.nan

    i = rng.integers(0, N, size=sample_pairs)
    j = rng.integers(0, N, size=sample_pairs)
    mask = i != j
    i, j = i[mask], j[mask]
    if len(i) == 0:
        return np.nan

    if Dref is not None:
        dH = Dref[i, j]
    else:
        dH = np.linalg.norm(X[i] - X[j], axis=1)

    dL = np.linalg.norm(emb[i] - emb[j], axis=1)
    r, _ = pearsonr(dH, dL)
    return float(r)


def compute_metrics(X, emb, labels, Dref=None, n_neighbors_trust=10):
    # trustworthiness precisa n_neighbors < N
    n = X.shape[0]
    ktrust = min(max(1, n_neighbors_trust), n - 1)

    tw = trustworthiness(X, emb, n_neighbors=ktrust)

    # silhouette exige >=2 classes
    n_classes = len(np.unique(labels))
    if n_classes < 2:
        sil = np.nan
    else:
        # amostra p/ acelerar
        sample_size = min(SIL_SAMPLE_MAX, n - 1)
        sil = silhouette_score(emb, labels, sample_size=sample_size, random_state=0)

    corr = _pairwise_corr_from_pairs(X, emb, sample_pairs=PAIR_SAMPLES, random_state=0, Dref=Dref)

    knn = KNeighborsClassifier(n_neighbors=6, weights="distance")
    acc_knn = cross_val_score(knn, emb, labels, cv=5, n_jobs=-1).mean()

    return {
        "trustworthiness": float(tw),
        "distance_corr":   float(corr),
        "silhouette":      float(sil) if np.isfinite(sil) else np.nan,
        "knn_cv_acc":      float(acc_knn),
    }


def eval_classifiers(emb, y):
    results = {}

    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=6, weights="distance"))
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale"))
    rf  = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0)

    results["KNN_acc"] = cross_val_score(knn, emb, y, cv=5, n_jobs=-1, scoring="accuracy").mean()
    results["SVM_acc"] = cross_val_score(svm, emb, y, cv=5, n_jobs=-1, scoring="accuracy").mean()
    results["RF_acc"]  = cross_val_score(rf,  emb, y, cv=5, n_jobs=-1, scoring="accuracy").mean()

    results["KNN_f1"]  = cross_val_score(knn, emb, y, cv=5, n_jobs=-1, scoring="f1_macro").mean()
    results["SVM_f1"]  = cross_val_score(svm, emb, y, cv=5, n_jobs=-1, scoring="f1_macro").mean()
    results["RF_f1"]   = cross_val_score(rf,  emb, y, cv=5, n_jobs=-1, scoring="f1_macro").mean()

    return {k: float(v) for k, v in results.items()}


# =========================
#   PLOT UTIL
# =========================
def save_embedding_plot(emb, y, title, out_path, max_points=5000, random_state=0):
    emb = np.asarray(emb)
    y = np.asarray(y)

    if emb.shape[1] != 2:
        raise ValueError("Embedding não é 2D; ajuste EMBED_TRAIN=2 para plotar.")

    n = emb.shape[0]
    if n > max_points:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(n, size=max_points, replace=False)
        embp = emb[idx]
        yp = y[idx]
    else:
        embp = emb
        yp = y

    plt.figure(figsize=(7, 6))
    plt.scatter(embp[:, 0], embp[:, 1], c=yp, s=8, alpha=0.85)
    plt.title(title)
    plt.xlabel("dim-1")
    plt.ylabel("dim-2")
    plt.tight_layout()
    plt.savefig(out_path, dpi=PLOT_DPI)
    plt.close()


# =========================
#   LLE "SAFE" (fallback)
# =========================
def safe_lle(X, n_neighbors=10, n_components=2, random_state=0):
    try:
        emb = LocallyLinearEmbedding(
            n_neighbors=n_neighbors,
            n_components=n_components,
            method="standard",
            eigen_solver="auto",
            random_state=random_state
        ).fit_transform(X)
        return emb, "standard/auto"
    except Exception as e1:
        print(f"[WARN] LLE standard/auto falhou: {type(e1).__name__}: {e1}")

    try:
        emb = LocallyLinearEmbedding(
            n_neighbors=n_neighbors,
            n_components=n_components,
            method="standard",
            eigen_solver="dense",
            random_state=random_state
        ).fit_transform(X)
        return emb, "standard/dense"
    except Exception as e2:
        print(f"[WARN] LLE standard/dense falhou: {type(e2).__name__}: {e2}")

    emb = LocallyLinearEmbedding(
        n_neighbors=n_neighbors,
        n_components=n_components,
        method="modified",
        eigen_solver="dense",
        random_state=random_state
    ).fit_transform(X)
    return emb, "modified/dense"


# =========================
#   LOAD OPENML ROBUSTO
# =========================
def prep_openml_X(df_X: pd.DataFrame) -> np.ndarray:
    Xo = pd.get_dummies(df_X, dummy_na=True)
    X = SimpleImputer(strategy="median").fit_transform(Xo)
    X = StandardScaler().fit_transform(X)
    return X.astype(np.float64)


def _stratified_subsample(X, y, max_n=3000, random_state=0):
    n = X.shape[0]
    if n <= max_n:
        return X, y

    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y, return_counts=True)
    frac = max_n / n

    idx_all = []
    for c, cnt in zip(classes, counts):
        idx_c = np.where(y == c)[0]
        take = max(1, int(np.round(cnt * frac)))
        take = min(take, len(idx_c))
        idx_all.append(rng.choice(idx_c, size=take, replace=False))

    idx = np.unique(np.concatenate(idx_all))
    # se passou do max_n por arredondamento, corta
    if len(idx) > max_n:
        idx = rng.choice(idx, size=max_n, replace=False)

    return X[idx], y[idx]


def load_openml(data_id: int):
    ds = fetch_openml(data_id=data_id, as_frame=True)
    X = prep_openml_X(ds.data)

    y_raw = np.array(ds.target).ravel()
    y = LabelEncoder().fit_transform(y_raw.astype(str))

    # subamostra p/ não travar
    X, y = _stratified_subsample(X, y, max_n=MAX_SAMPLES_RUN, random_state=0)

    return X, y


def load_openml_by_name(name: str, version=None, try_versions=30):
    # Se o usuário pediu version específica, tenta só ela
    if version is not None:
        ds = fetch_openml(name=name, version=version, as_frame=True)
    else:
        # 1) tenta active
        try:
            ds = fetch_openml(name=name, version="active", as_frame=True)
        except Exception:
            # 2) tenta versões 1..try_versions
            last_err = None
            ds = None
            for v in range(1, try_versions + 1):
                try:
                    ds = fetch_openml(name=name, version=v, as_frame=True)
                    break
                except Exception as e:
                    last_err = e
            if ds is None:
                raise last_err  # não achou nenhuma versão

    X = prep_openml_X(ds.data)
    y_raw = np.array(ds.target).ravel()
    y = LabelEncoder().fit_transform(y_raw.astype(str))

    X, y = _stratified_subsample(X, y, max_n=MAX_SAMPLES_RUN, random_state=0)

    return X, y, ds.details.get("name", name), ds.details.get("version", None), ds.details.get("id", None)


def safe_dirname(name: str) -> str:
    # remove chars proibidos no Windows
    return re.sub(r'[<>:"/\\|?*]+', "_", str(name)).strip()


# =============================
# FUNÇÃO DE EXPERIMENTO GERAL
# =============================
def run_experiment(X, y, dataset_name):
    dataset_name = safe_dirname(dataset_name)

    print(f"\n============================")
    print(f"  Dataset: {dataset_name}")
    print(f"  Formato X: {X.shape}")
    print(f"============================")

    n = X.shape[0]
    if n < 5:
        print(f"[PULOU] {dataset_name}: muito pequeno (N={n})")
        return

    k_graph = min(N_NEIGHBORS_GRAPH, n - 1)
    k_trust = min(N_NEIGHBORS_TRUST, n - 1)

    ds_fig_dir = os.path.join(FIG_DIR, dataset_name)
    os.makedirs(ds_fig_dir, exist_ok=True)

    # -------- SEI-ISOMAP --------
    emb_sei, Ddiff = sei_isomap(
        X, y=y,
        n_neighbors=k_graph,
        alpha_same=-0.1,
        alpha_diff=1.0,
        n_components=EMBED_TRAIN,
        distance_mode="stochastic",
        steps=DIFF_STEPS
    )

    # -------- ISOMAP --------
    emb_iso = Isomap(n_neighbors=k_graph, n_components=EMBED_TRAIN).fit_transform(X)

    # -------- PCA --------
    emb_pca = PCA(n_components=EMBED_TRAIN, random_state=0).fit_transform(X)

    # -------- LLE (SAFE) --------
    emb_lle, lle_mode = safe_lle(
        X, n_neighbors=k_graph, n_components=EMBED_TRAIN, random_state=0
    )

    # -------- Laplacian Eigenmaps --------
    emb_le = SpectralEmbedding(
        n_components=EMBED_TRAIN,
        n_neighbors=k_graph,
        random_state=0
    ).fit_transform(X)

    # -------- SALVA FIGURAS --------
    save_embedding_plot(emb_sei, y, f"{dataset_name} - SEI-ISOMAP", os.path.join(ds_fig_dir, "SEI_ISOMAP.png"), PLOT_MAX_POINTS)
    save_embedding_plot(emb_iso, y, f"{dataset_name} - ISOMAP",     os.path.join(ds_fig_dir, "ISOMAP.png"),     PLOT_MAX_POINTS)
    save_embedding_plot(emb_pca, y, f"{dataset_name} - PCA",       os.path.join(ds_fig_dir, "PCA.png"),       PLOT_MAX_POINTS)
    save_embedding_plot(emb_lle, y, f"{dataset_name} - LLE ({lle_mode})", os.path.join(ds_fig_dir, "LLE.png"), PLOT_MAX_POINTS)
    save_embedding_plot(emb_le,  y, f"{dataset_name} - Laplacian Eigenmaps", os.path.join(ds_fig_dir, "LAPLACIAN.png"), PLOT_MAX_POINTS)

    # -------- Métricas --------
    metrics_sei = compute_metrics(X, emb_sei, y, Dref=Ddiff, n_neighbors_trust=k_trust)
    metrics_iso = compute_metrics(X, emb_iso, y, Dref=None,  n_neighbors_trust=k_trust)
    metrics_pca = compute_metrics(X, emb_pca, y, Dref=None,  n_neighbors_trust=k_trust)
    metrics_lle = compute_metrics(X, emb_lle, y, Dref=None,  n_neighbors_trust=k_trust)
    metrics_le  = compute_metrics(X, emb_le,  y, Dref=None,  n_neighbors_trust=k_trust)

    # -------- Classificadores --------
    scores_sei = eval_classifiers(emb_sei, y)
    scores_iso = eval_classifiers(emb_iso, y)
    scores_pca = eval_classifiers(emb_pca, y)
    scores_lle = eval_classifiers(emb_lle, y)
    scores_le  = eval_classifiers(emb_le,  y)

    # -------- PRINT --------
    print("\n=== TRUSTWORTHINESS ===")
    print(f"SEI-ISOMAP : {metrics_sei['trustworthiness']:.4f}")
    print(f"ISOMAP     : {metrics_iso['trustworthiness']:.4f}")
    print(f"PCA        : {metrics_pca['trustworthiness']:.4f}")
    print(f"LLE({lle_mode}) : {metrics_lle['trustworthiness']:.4f}")
    print(f"Laplacian  : {metrics_le['trustworthiness']:.4f}")

    print("\n=== DISTANCE CORRELATION ===")
    print(f"SEI-ISOMAP : {metrics_sei['distance_corr']:.4f}")
    print(f"ISOMAP     : {metrics_iso['distance_corr']:.4f}")
    print(f"PCA        : {metrics_pca['distance_corr']:.4f}")
    print(f"LLE({lle_mode}) : {metrics_lle['distance_corr']:.4f}")
    print(f"Laplacian  : {metrics_le['distance_corr']:.4f}")

    print("\n=== SILHOUETTE ===")
    print(f"SEI-ISOMAP : {metrics_sei['silhouette']:.4f}")
    print(f"ISOMAP     : {metrics_iso['silhouette']:.4f}")
    print(f"PCA        : {metrics_pca['silhouette']:.4f}")
    print(f"LLE({lle_mode}) : {metrics_lle['silhouette']:.4f}")
    print(f"Laplacian  : {metrics_le['silhouette']:.4f}")

    print("\n=== CLASSIFICADORES (acc / f1) ===")
    for clf in ["KNN", "SVM", "RF"]:
        print(f"\n--- {clf} ---")
        print(f"SEI-ISOMAP acc={scores_sei[clf+'_acc']:.4f}, f1={scores_sei[clf+'_f1']:.4f}")
        print(f"ISOMAP     acc={scores_iso[clf+'_acc']:.4f}, f1={scores_iso[clf+'_f1']:.4f}")
        print(f"PCA        acc={scores_pca[clf+'_acc']:.4f}, f1={scores_pca[clf+'_f1']:.4f}")
        print(f"LLE        acc={scores_lle[clf+'_acc']:.4f}, f1={scores_lle[clf+'_f1']:.4f}")
        print(f"Laplacian  acc={scores_le[clf+'_acc']:.4f}, f1={scores_le[clf+'_f1']:.4f}")

    # -------- CSV --------
    csv_path = os.path.join(OUT_DIR, f"{dataset_name}_comparacao.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("metrica,SEI_ISOMAP,ISOMAP,PCA,LLE,LAPLACIAN,lle_mode\n")
        f.write(f"trustworthiness,{metrics_sei['trustworthiness']:.6f},{metrics_iso['trustworthiness']:.6f},{metrics_pca['trustworthiness']:.6f},{metrics_lle['trustworthiness']:.6f},{metrics_le['trustworthiness']:.6f},{lle_mode}\n")
        f.write(f"distance_corr,{metrics_sei['distance_corr']:.6f},{metrics_iso['distance_corr']:.6f},{metrics_pca['distance_corr']:.6f},{metrics_lle['distance_corr']:.6f},{metrics_le['distance_corr']:.6f},{lle_mode}\n")
        f.write(f"silhouette,{metrics_sei['silhouette']:.6f},{metrics_iso['silhouette']:.6f},{metrics_pca['silhouette']:.6f},{metrics_lle['silhouette']:.6f},{metrics_le['silhouette']:.6f},{lle_mode}\n")
        f.write(f"KNN_acc,{scores_sei['KNN_acc']:.6f},{scores_iso['KNN_acc']:.6f},{scores_pca['KNN_acc']:.6f},{scores_lle['KNN_acc']:.6f},{scores_le['KNN_acc']:.6f},{lle_mode}\n")
        f.write(f"SVM_acc,{scores_sei['SVM_acc']:.6f},{scores_iso['SVM_acc']:.6f},{scores_pca['SVM_acc']:.6f},{scores_lle['SVM_acc']:.6f},{scores_le['SVM_acc']:.6f},{lle_mode}\n")
        f.write(f"RF_acc,{scores_sei['RF_acc']:.6f},{scores_iso['RF_acc']:.6f},{scores_pca['RF_acc']:.6f},{scores_lle['RF_acc']:.6f},{scores_le['RF_acc']:.6f},{lle_mode}\n")

    print(f"\nCSV salvo em: {csv_path}")
    print(f"Figuras salvas em: {ds_fig_dir}\n")


# =========================
# DATASETS POR ID (OpenML data_id)
# =========================
DATASET_IDS = {
    "Iris": 61,
    "Wine": 187,
    "Seeds": 1499,
    "Glass": 41,
    "Digits": 28,
    "Vehicle": 54,
    "Yeast": 181,
    "Blood": 1464,
    "KC1": 1067,
    "MFeatFourier": 14,
    "Cardio_ID": 1466,
    "Haberman_ID": 42,
    "HeartStatlog_ID": 53,
    "Sonar_ID": 40,
    "Servo_ID": 46292,
    "Speech_ID": 40910,
    "Datatrieve_ID": 40806,
    "HayesRoth_ID": 329,
    "MNIST": 784,
    "transplant": 544,
    "satimage_v1": 182,
}

# =========================
# DATASETS POR NOME (OpenML name/version)
# =========================
DATASET_SPECS = [
    ("theorem", None),
    ("newton_hema", None),
    ("wildcat", 2),
    ("machine_cpu", None),
    ("grub_damage", 2),
    ("female-bladder", 2),
    ("triazines", 2),
    ("male_lung", 2),
]

# =========================
# EXECUÇÃO
# =========================
def main():
    datasets = {}

    # 1) por ID
    for name, did in DATASET_IDS.items():
        try:
            datasets[name] = load_openml(did)
        except Exception as e:
            print(f"[PULOU-ID] {name} (id={did}) -> {type(e).__name__}: {e}")

    # 2) por NOME
    for name, ver in DATASET_SPECS:
        try:
            X, y, real_name, real_ver, real_id = load_openml_by_name(name=name, version=ver)
            tag = f"{real_name}_v{real_ver}" if real_ver is not None else real_name
            datasets[tag] = (X, y)
            print(f"[OK-NOME] {name} (req ver={ver}) -> OpenML: {tag} (id={real_id})")
        except Exception as e:
            print(f"[PULOU-NOME] {name} (version={ver}) -> {type(e).__name__}: {e}")

    # roda tudo
    for name, (X, y) in datasets.items():
        try:
            run_experiment(X, y, name)
        except Exception as e:
            print(f"[ERRO NO DATASET] {name} -> {type(e).__name__}: {e}")

    print("\nProcesso concluído.")

if __name__ == "__main__":
    main()
