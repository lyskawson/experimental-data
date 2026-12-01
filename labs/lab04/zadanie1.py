from __future__ import annotations

import argparse
import base64
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from PIL import Image

FS = 200
N = 40
T = np.arange(N) / FS
K = np.arange(N)
BIN_SPACING = FS / N
PHASE_THRESHOLD = 1e-8
IMAGE_PEAKS = ((39, 39), (-39, -39), (43, 43), (-43, -43))
NOTCH_INNER = 4
NOTCH_OUTER = 8
EVALUATION_RADIUS = 10

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.25,
        "pdf.fonttype": 42,
    }
)


def phase_stem(ax, spectrum: np.ndarray, bins: np.ndarray = K) -> None:
    significant = (np.abs(spectrum[bins]) / N) >= PHASE_THRESHOLD
    ax.stem(bins[significant], np.angle(spectrum[bins][significant]), basefmt=" ")
    ax.set(
        xlim=(bins[0] - 0.5, bins[-1] + 0.5),
        xticks=bins[::4],
        ylim=(-3.5, 3.5),
        yticks=[-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi],
        yticklabels=[r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"],
        xlabel="Numer prążka $k$",
        ylabel="Faza [rad]",
    )


def compare_signals(
    signals: tuple[np.ndarray, np.ndarray], spectra: tuple[np.ndarray, np.ndarray], path: Path
) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(9.4, 5.85), layout="constrained")
    for col, title in enumerate(("50 Hz jako sinus", "50 Hz jako cosinus")):
        time, amplitude, phase = axes[:, col]
        time.stem(T, signals[col], basefmt=" ")
        time.set(title=title, xlabel="Czas [s]", ylabel="Amplituda", ylim=(-3.35, 3.35))
        amplitude.stem(K, np.abs(spectra[col]) / N, basefmt=" ")
        amplitude.set(ylabel=r"$|X[k]|/N$", ylim=(0, 1.14), xlim=(-0.5, N - 0.5))
        phase_stem(phase, spectra[col])
        for ax in (amplitude, phase):
            ax.set_xticks([0, 4, 10, 15, 20, 25, 30, 36, 39])
    fig.savefig(path)
    plt.close(fig)


def window_properties(window: np.ndarray, null: float) -> tuple[float, float]:
    # Dense sampling measures the window response, separate from the 40-bin signal DFT.
    points = 65_536
    frequency = np.fft.rfftfreq(points, 1 / FS)
    response = np.abs(np.fft.rfft(window, points)) / window.sum()
    return 2 * null, 20 * np.log10(response[frequency >= null].max())


def spectral_leakage(path: Path) -> dict[str, float]:
    signal = 2 * np.sin(2 * np.pi * 23 * T)
    rectangular = np.ones(N)
    hann = np.hanning(N)
    spectrum = np.fft.fft(signal)
    windowed = np.fft.fft(signal * hann)
    positive = K[: N // 2 + 1]
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 4.5), layout="constrained")

    upper, amplitude, phase_rect, phase_hann = axes.flat
    upper.plot(T, signal, "o-", ms=2.7, lw=1, label="Bez okna")
    upper.plot(T, signal * hann, "s-", ms=2.4, lw=1, label="Hann")
    upper.set(xlabel="Czas [s]", ylabel="Amplituda", ylim=(-2.95, 2.3))
    upper.legend(loc="lower center", fontsize=8, ncol=2)

    frequency = positive * BIN_SPACING
    amplitude.semilogy(frequency, np.abs(spectrum[positive]) / N, "o-", ms=3, label="Bez okna")
    amplitude.semilogy(frequency, np.abs(windowed[positive]) / N, "s-", ms=3, label="Hann")
    amplitude.axvline(23, lw=0.8, ls=":", color="0.35", label="23 Hz")
    amplitude.set(xlabel="Częstotliwość [Hz]", ylabel=r"$|X[k]|/N$", xlim=(-2, 102))
    amplitude.legend(fontsize=8, loc="upper right")

    phase_stem(phase_rect, spectrum, positive)
    phase_rect.set_title("Faza bez okna")
    phase_stem(phase_hann, windowed, positive)
    phase_hann.set_title("Faza z oknem Hanna")
    fig.savefig(path)
    plt.close(fig)

    peaks = np.abs(spectrum[positive]) / N
    windowed_peaks = np.abs(windowed[positive]) / N
    rect_width, rect_sidelobe = window_properties(rectangular, FS / N)
    hann_width, hann_sidelobe = window_properties(hann, 2 * FS / (N - 1))
    return {
        "PeakBin": positive[np.argmax(peaks)],
        "RectPeak": peaks.max(),
        "HannPeak": windowed_peaks.max(),
        "HannCorrectedPeak": windowed_peaks.max() / hann.mean(),
        "HannGain": hann.mean(),
        "RectWidth": rect_width,
        "HannWidth": hann_width,
        "RectSidelobe": rect_sidelobe,
        "HannSidelobe": hann_sidelobe,
    }


def filter_signal(
    signal: np.ndarray, spectrum: np.ndarray, reference: np.ndarray, path: Path
) -> dict[str, float]:
    positive_bin = int(50 / BIN_SPACING)
    negative_bin = (-positive_bin) % N
    filtered = spectrum.copy()
    filtered[[positive_bin, negative_bin]] = 0
    restored = np.fft.ifft(filtered)
    one_bin = spectrum.copy()
    one_bin[positive_bin] = 0

    fig, ax = plt.subplots(figsize=(9.4, 3.45), layout="constrained")
    ax.plot(T, signal, "o-", lw=1, ms=3, label="Sygnał oryginalny")
    ax.plot(T, restored.real, "s-", lw=1, ms=3, label="Po usunięciu 50 Hz")
    ax.set(xlabel="Czas [s]", ylabel="Amplituda", ylim=(-3.35, 3.35))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, fontsize=8)
    fig.savefig(path)
    plt.close(fig)

    return {
        "FilterError": np.max(np.abs(restored.real - reference)),
        "FilterImag": np.max(np.abs(restored.imag)),
        "OneBinImag": np.max(np.abs(np.fft.ifft(one_bin).imag)),
    }


def load_noisy_image() -> np.ndarray:
    with Image.open(BytesIO(base64.b64decode(ASSIGNMENT_JPEG))) as image:
        return np.asarray(image.convert("L"), dtype=float)


def reject_image_peaks(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    spectrum = np.fft.fftshift(np.fft.fft2(image))
    rows, cols = image.shape
    u, v = np.meshgrid(np.arange(cols) - cols // 2, np.arange(rows) - rows // 2)
    distance = np.minimum.reduce([np.hypot(u - ku, v - kv) for ku, kv in IMAGE_PEAKS])
    transition = np.clip((distance - NOTCH_INNER) / (NOTCH_OUTER - NOTCH_INNER), 0, 1)
    mask = 0.5 - 0.5 * np.cos(np.pi * transition)
    filtered = spectrum * mask
    restored = np.fft.ifft2(np.fft.ifftshift(filtered))
    return spectrum, filtered, restored, distance


def filter_image(path: Path) -> dict[str, float]:
    image = load_noisy_image()
    spectrum, filtered, restored, distance = reject_image_peaks(image)
    band = distance <= EVALUATION_RADIUS
    power_before = np.sum(np.abs(spectrum[band]) ** 2)
    power_after = np.sum(np.abs(filtered[band]) ** 2)

    fig, axes = plt.subplots(2, 2, figsize=(8.0, 7.4), layout="constrained")
    for ax, data, title in zip(axes[0], (image, restored.real), ("Obraz wejściowy", "Po 2D IDFT")):
        ax.imshow(data, cmap="gray", vmin=0, vmax=255, interpolation="none")
        ax.set_title(title)
        ax.axis("off")

    rows, cols = image.shape
    span = 75
    region = np.s_[rows // 2 - span : rows // 2 + span + 1, cols // 2 - span : cols // 2 + span + 1]
    scale = (-span - 0.5, span + 0.5, span + 0.5, -span - 0.5)
    peak_amplitude = abs(spectrum[rows // 2, cols // 2])
    for ax, data, title in zip(
        axes[1], (spectrum, filtered), ("Widmo wejściowe", "Widmo po filtracji")
    ):
        db = 20 * np.log10(np.maximum(np.abs(data[region]) / peak_amplitude, 1e-8))
        heatmap = ax.imshow(
            db, cmap="magma", vmin=-80, vmax=-20, extent=scale, interpolation="nearest"
        )
        ax.grid(False)
        for u, v in IMAGE_PEAKS:
            ax.add_patch(Circle((u, v), NOTCH_OUTER, fill=False, ec="cyan", lw=0.7))
        ax.set(
            title=title,
            xlabel="Prążek poziomy $u$",
            ylabel="Prążek pionowy $v$",
            xticks=[-60, -39, 0, 39, 60],
            yticks=[-60, -39, 0, 39, 60],
        )
    fig.colorbar(heatmap, ax=axes[1], label="Moduł względem DC [dB]", shrink=0.84, pad=0.035)
    fig.savefig(path, dpi=220)
    plt.close(fig)

    return {
        "ImageBandReduction": 10 * np.log10(power_before / power_after),
        "ImageBandRemaining": 100 * power_after / power_before,
        "ImageMean": image.mean(),
        "ImageFilteredMean": restored.real.mean(),
        "ImageImag": np.max(np.abs(restored.imag)),
        "ImagePeriod": 1 / np.hypot(39 / cols, 39 / rows),
    }


def write_results(destination: Path, values: dict[str, float]) -> None:
    lines = ["% Generated by zadanie1.py."]
    for name, value in values.items():
        precision = ".2e" if name.endswith(("Error", "Imag")) and value < 1e-4 else ".4g"
        lines.append(rf"\newcommand{{\{name}}}{{\num{{{value:{precision}}}}}}")
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the DFT experiments and generate report data."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent / "report"
    )
    destination = parser.parse_args().output_dir
    figures = destination / "images"
    figures.mkdir(parents=True, exist_ok=True)

    reference = 2 * np.sin(2 * np.pi * 20 * T)
    sine = reference + np.sin(2 * np.pi * 50 * T)
    cosine = reference + np.cos(2 * np.pi * 50 * T)
    sine_spectrum = np.fft.fft(sine)
    cosine_spectrum = np.fft.fft(cosine)
    compare_signals((sine, cosine), (sine_spectrum, cosine_spectrum), figures / "signals.pdf")

    results = spectral_leakage(figures / "leakage.pdf")
    results.update(filter_signal(sine, sine_spectrum, reference, figures / "filter.pdf"))
    results.update(filter_image(figures / "image.pdf"))
    write_results(destination / "results.tex", results)
    print(f"Figures and numerical results: {destination.resolve()}")


# Exact JPEG stream extracted from page 3 of the assignment with pdfimages.
ASSIGNMENT_JPEG = b"""
/9j/4AAQSkZJRgABAQEA3ADcAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0a
HBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIy
MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAKAAoADASIA
AhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQA
AAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3
ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWm
p6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEA
AwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSEx
BhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElK
U1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3
uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwCC5vEt
ovLi+97VFZWLSv58/TrzTNPsmlfzp+nvU99e/wDLCDr04oAde32R5EH6U+xsREvnTdfek0+wEY82
br71DqF80jeTD09qAGajfGRvKi57cU6wsBEvnS9evNS2OnhV82b681W1K+Lt5MP6UAV9UvzI3kw/
pUNlYhF82X9as2lgFXzZuvvVHVL8sfJg/SgCDUr4u3lQ/pRp+nhT503X3p1hYbR50315pl9fFj5M
P04oAlvtQz+6h/SptM0/pNL+tR6bp3/LWYc+9T3l8FHlQ/TigCzd3wT91F19qn0zTjI3nS/Xmqmm
WBkcSy/rWrdXywx+VEefagCa+vVgj8qLr04qtp9g9xJ5svT3osLF5382bOPer95eJbx+VF972oAL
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
"""


if __name__ == "__main__":
    main()
