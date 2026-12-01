from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator
from scipy.special import expit
from sklearn import datasets
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

LAB_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = LAB_DIR / "outputs"
REPORT_DIR = LAB_DIR / "report"
HOURS = np.array(
    [1, 1.25, 1.5, 1.75, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 4, 4.25, 4.5, 4.75, 5]
)
PASSED = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1])
CLASS_CENTERS = np.arange(10, 71, 10)
CLASS_COUNTS = {
    "I": [0, 18, 36, 42, 36, 18, 0],
    "II": [6, 6, 30, 66, 30, 6, 6],
    "III": [0, 6, 60, 36, 30, 12, 6],
    "IV": [6, 12, 30, 36, 60, 6, 0],
}
DBSCAN_SETTINGS = {
    "circles": (5, (0.11, 0.15, 0.19)),
    "moons": (5, (0.09, 0.11, 0.15)),
    "blobs": (10, (0.45, 0.55, 0.70)),
    "aniso": (5, (0.25, 0.45, 0.55)),
    "varied": (10, (1.00, 1.20, 1.40)),
    "no_structure": (5, (0.06, 0.09, 0.11)),
}
CLUSTER_COLORS = ("#0072b2", "#d55e00", "#009e73", "#a54883")


def fit_logistic(hours: np.ndarray, passed: np.ndarray) -> np.ndarray:
    design = np.column_stack((np.ones_like(hours), -hours))
    beta = np.zeros(2)
    for _ in range(50):
        probability = expit(design @ beta)
        gradient = design.T @ (probability - passed)
        if np.linalg.norm(gradient, ord=np.inf) < 1e-12:
            return beta
        weights = probability * (1 - probability)
        hessian = design.T @ (weights[:, None] * design)
        beta -= np.linalg.solve(hessian, gradient)
    raise RuntimeError("Newton's method did not converge for the logistic model.")


def distribution_statistics() -> pd.DataFrame:
    rows = []
    for series, counts in CLASS_COUNTS.items():
        total = sum(counts)
        mean = (CLASS_CENTERS @ counts) / total
        offsets = CLASS_CENTERS - mean
        c1, c2, c3, c4 = [((offsets**k) @ counts) / total for k in range(1, 5)]
        deviation = np.sqrt(c2)
        rows.append(
            (
                series,
                total,
                mean,
                c1,
                c2,
                c3,
                c4,
                deviation,
                c3 / deviation**3,
                c4 / deviation**4,
                100 * deviation / mean,
            )
        )
    return pd.DataFrame(
        rows, columns=["series", "N", "mean", "C1", "C2", "C3", "C4", "s", "g", "K", "v_percent"]
    )


def generate_datasets() -> dict[str, np.ndarray]:
    n_samples, seed, random_state = 500, 30, 170
    circles, _ = datasets.make_circles(
        n_samples=n_samples, factor=0.5, noise=0.05, random_state=seed
    )
    moons, _ = datasets.make_moons(n_samples=n_samples, noise=0.05, random_state=seed)
    blobs, _ = datasets.make_blobs(n_samples=n_samples, random_state=seed)
    no_structure = np.random.RandomState(seed).rand(n_samples, 2)
    coordinates, _ = datasets.make_blobs(n_samples=n_samples, random_state=random_state)
    aniso = np.dot(coordinates, [[0.6, -0.6], [-0.4, 0.8]])
    varied, _ = datasets.make_blobs(
        n_samples=n_samples, cluster_std=[1.0, 2.5, 0.5], random_state=random_state
    )
    return dict(
        circles=circles,
        moons=moons,
        blobs=blobs,
        aniso=aniso,
        varied=varied,
        no_structure=no_structure,
    )


def analyze_clusters(
    samples: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], dict[str, pd.DataFrame]]:
    summary, sensitivity, distances, assignments = [], [], {}, {}
    for name, points in samples.items():
        min_samples, radii = DBSCAN_SETTINGS[name]
        distances[name] = np.sort(
            NearestNeighbors(n_neighbors=min_samples).fit(points).kneighbors(points)[0][:, -1]
        )
        eps = radii[1]
        settings = [(radius, min_samples) for radius in radii]
        settings.append((eps, 10 if min_samples == 5 else 5))
        for radius, minimum in settings:
            labels = DBSCAN(eps=radius, min_samples=minimum).fit_predict(points)
            clusters = len(np.unique(labels[labels >= 0]))
            noise = np.count_nonzero(labels == -1)
            sensitivity.append((name, radius, minimum, clusters, noise))
            if (radius, minimum) == (eps, min_samples):
                dbscan_labels = labels
                summary.append((name, radius, minimum, clusters, noise))
        frame = pd.DataFrame(points, columns=["x1", "x2"])
        frame["DBSCAN"] = dbscan_labels
        for k in (3, 4):
            model = KMeans(
                n_clusters=k, init="k-means++", n_init=30, random_state=30, algorithm="lloyd"
            )
            frame[f"k={k}"] = model.fit_predict(points)
        assignments[name] = frame
    return (
        pd.DataFrame(summary, columns=["dataset", "eps", "min_samples", "clusters", "noise"]),
        pd.DataFrame(sensitivity, columns=["dataset", "eps", "min_samples", "clusters", "noise"]),
        distances,
        assignments,
    )


def save_figure(fig: plt.Figure, name: str) -> None:
    fig.savefig(REPORT_DIR / "images" / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def format_tick(value: float, _position: int) -> str:
    return f"{value:g}".replace(".", ",").replace("-", "−")


def plot_logistic(beta: np.ndarray) -> None:
    time = np.linspace(HOURS.min(), HOURS.max(), 400)
    logits = beta[0] - beta[1] * time
    midpoint = beta[0] / beta[1]
    fig, (probability, logit) = plt.subplots(1, 2, figsize=(7, 2.9), layout="constrained")
    probability.plot(time, expit(logits), label="model", color=CLUSTER_COLORS[0], linewidth=2)
    probability.scatter(HOURS, PASSED, label="obserwacje", s=23, c="#222222", zorder=3)
    probability.annotate(
        "2 obserwacje",
        (1.75, 0),
        xytext=(1.08, 0.26),
        arrowprops={"arrowstyle": "-", "color": "#555555"},
        fontsize=8,
    )
    probability.axhline(0.5, color="0.55", linestyle=":", linewidth=1)
    probability.set(ylim=(-0.09, 1.09), ylabel="Prawdopodobieństwo zaliczenia")
    probability.yaxis.set_major_formatter(FuncFormatter(format_tick))
    probability.legend(loc="upper left", frameon=False, fontsize=8)
    logit.plot(time, logits, color=CLUSTER_COLORS[0], linewidth=2)
    logit.axhline(0, color="0.55", linestyle=":", linewidth=1)
    logit.set(ylabel="Logit zaliczenia")
    for ax in (probability, logit):
        ax.axvline(midpoint, color="0.55", linestyle=":", linewidth=1)
        ax.set(xlabel="Czas nauki [h]", xlim=(0.8, 5.2), xticks=range(1, 6))
    save_figure(fig, "task1_logistic")


def plot_histograms() -> None:
    edges = np.arange(5, 76, 10)
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.0), sharex=True, sharey=True, layout="constrained")
    for ax, (series, counts) in zip(axes.flat, CLASS_COUNTS.items(), strict=True):
        ax.stairs(counts, edges, fill=True, color="#dce8f0", linewidth=0)
        ax.stairs(counts, edges, color="#173b55", linewidth=1.1)
        ax.vlines(
            edges[1:-1], 0, np.minimum(counts[:-1], counts[1:]), linewidth=0.7, color="#637b8c"
        )
        ax.set(
            title=f"Szereg {series}",
            xlim=(5, 75),
            ylim=(0, 71),
            xticks=edges,
            yticks=[0, 20, 40, 60],
        )
    fig.supxlabel("Granice klas", fontsize=10)
    fig.supylabel("Liczność", fontsize=10)
    save_figure(fig, "task2_histograms")


def plot_distances(distances: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(7, 3.5), sharex=True, layout="constrained")
    for ax, (name, values) in zip(axes.flat, distances.items(), strict=True):
        minimum, (low, eps, high) = DBSCAN_SETTINGS[name]
        ax.plot(np.arange(1, len(values) + 1), values, color="#222222", linewidth=1.3)
        ax.axhline(eps, color=CLUSTER_COLORS[0], linewidth=1.2)
        for radius in (low, high):
            ax.axhline(radius, color="0.55", linestyle="--", linewidth=0.9)
        ax.set(
            title=f"{name}  (m = {minimum})",
            xlim=(1, 500),
            xticks=[100, 300, 500],
            ylim=(0, 1.04 * max(values.max(), high)),
        )
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_formatter(FuncFormatter(format_tick))
    fig.supxlabel("Pozycja w szeregu uporządkowanym", fontsize=10)
    fig.supylabel("Odległość od sąsiada", fontsize=10)
    save_figure(fig, "task3_distances")


def plot_clusters(assignments: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(6, 3, figsize=(7, 7.24), layout="constrained")
    methods = ["DBSCAN", "k=3", "k=4"]
    titles = ["DBSCAN", "k-średnich, k = 3", "k-średnich, k = 4"]
    for row, frame in enumerate(assignments.values()):
        for col, method in enumerate(methods):
            ax = axes[row, col]
            for label, group in frame.groupby(method, sort=True):
                color = "#777777" if label == -1 else CLUSTER_COLORS[label]
                ax.scatter(
                    group.x1,
                    group.x2,
                    s=4.5 if label == -1 else 4,
                    marker="x" if label == -1 else "o",
                    color=color,
                    linewidths=0.55 if label == -1 else 0,
                    alpha=0.85,
                )
            ax.set_aspect("equal", adjustable="box")
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_formatter(FuncFormatter(format_tick))
            ax.yaxis.set_major_formatter(FuncFormatter(format_tick))
            ax.tick_params(labelsize=7, length=2, pad=2)
            ax.grid(False)
            if row == 0:
                ax.set_title(titles[col], fontsize=10, pad=8)
    fig.get_layout_engine().set(rect=(0.105, 0, 0.885, 1))
    fig.canvas.draw()
    for ax, name in zip(axes[:, 0], assignments, strict=True):
        bounds = ax.get_position()
        fig.text(0.005, bounds.y0 + bounds.height / 2, name, fontsize=8.5, va="center")
    save_figure(fig, "task3_clusters")


def number(value: float, precision: int = 4) -> str:
    if abs(value) < 0.5 * 10**-precision:
        value = 0.0
    return rf"\num{{{value:.{precision}f}}}"


def write_table(name: str, headers: list[str], rows: list[list[str]]) -> None:
    lines = [rf"\begin{{tabular}}{{l{'r' * (len(headers) - 1)}}}", r"\toprule"]
    lines += [" & ".join(headers) + r" \\", r"\midrule"]
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (REPORT_DIR / "tables" / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")


def write_distribution_table(statistics: pd.DataFrame) -> None:
    write_table(
        "task2_statistics",
        [
            "Szereg",
            "$N$",
            r"$\bar X$",
            "$C_1$",
            "$C_2$",
            "$C_3$",
            "$C_4$",
            "$s$",
            "$g$",
            "$K$",
            r"$v$ [\%]",
        ],
        [
            [
                row.series,
                str(row.N),
                number(row.mean, 2),
                number(row.C1, 0),
                number(row.C2, 2),
                number(row.C3, 2),
                number(row.C4, 2),
                number(row.s, 2),
                number(row.g, 3),
                number(row.K, 3),
                number(row.v_percent, 2),
            ]
            for row in statistics.itertuples(index=False)
        ],
    )


def write_cluster_table(sensitivity: pd.DataFrame) -> None:
    rows = []
    for name, group in sensitivity.groupby("dataset", sort=False):
        low, selected, high, alternative = list(group.itertuples(index=False))
        results = [f"{row.clusters}/{row.noise}" for row in (low, selected, high, alternative)]
        rows.append(
            [
                name.replace("_", r"\_"),
                str(selected.min_samples),
                number(low.eps, 2),
                results[0],
                number(selected.eps, 2),
                rf"\textbf{{{results[1]}}}",
                number(high.eps, 2),
                results[2],
                str(alternative.min_samples),
                results[3],
            ]
        )
    write_table(
        "task3_dbscan",
        [
            "Zbiór",
            "$m$",
            r"$\varepsilon_-$",
            "$L/S$",
            r"$\varepsilon$",
            "$L/S$",
            r"$\varepsilon_+$",
            "$L/S$",
            "$m'$",
            "$L/S$",
        ],
        rows,
    )


def write_logistic_results(beta: np.ndarray) -> None:
    values = {
        "BetaZero": (beta[0], 5),
        "BetaOne": (beta[1], 5),
        "LogitSlope": (-beta[1], 5),
        "HalfTime": (beta[0] / beta[1], 2),
        "OddsMultiplier": (np.exp(-beta[1]), 2),
        "ProbabilityTwo": (100 * expit(beta[0] - 2 * beta[1]), 1),
        "ProbabilityThree": (100 * expit(beta[0] - 3 * beta[1]), 1),
        "ProbabilityFour": (100 * expit(beta[0] - 4 * beta[1]), 1),
    }
    macros = [
        rf"\newcommand{{\{key}}}{{{number(value, digits)}}}"
        for key, (value, digits) in values.items()
    ]
    (REPORT_DIR / "results.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")


def main() -> None:
    for directory in (OUTPUT_DIR, REPORT_DIR / "images", REPORT_DIR / "tables"):
        directory.mkdir(parents=True, exist_ok=True)
    beta = fit_logistic(HOURS, PASSED)
    pd.DataFrame({"beta0": [beta[0]], "beta1": [beta[1]]}).to_csv(
        OUTPUT_DIR / "task1_coefficients.csv", index=False
    )
    logits = beta[0] - beta[1] * HOURS
    pd.DataFrame(
        {"hours": HOURS, "passed": PASSED, "probability": expit(logits), "logit": logits}
    ).to_csv(OUTPUT_DIR / "task1_observations.csv", index=False)
    statistics = distribution_statistics()
    statistics.to_csv(OUTPUT_DIR / "task2_statistics.csv", index=False)
    with threadpool_limits(limits=1):
        summary, sensitivity, distances, assignments = analyze_clusters(generate_datasets())
    summary.to_csv(OUTPUT_DIR / "task3_dbscan.csv", index=False)
    sensitivity.to_csv(OUTPUT_DIR / "task3_sensitivity.csv", index=False)
    pd.concat(assignments, names=["dataset", "point"]).to_csv(OUTPUT_DIR / "task3_assignments.csv")
    pd.DataFrame(distances).to_csv(OUTPUT_DIR / "task3_neighbor_distances.csv", index=False)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.20,
            "font.size": 9,
            "pdf.fonttype": 42,
        }
    )
    plot_logistic(beta)
    plot_histograms()
    plot_distances(distances)
    plot_clusters(assignments)
    write_logistic_results(beta)
    write_distribution_table(statistics)
    write_cluster_table(sensitivity)
    print(f"Logistic model: beta0={beta[0]:.8f}, beta1={beta[1]:.8f}")
    print(statistics.to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
