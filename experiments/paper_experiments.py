"""Reproduces every number in the fracmem paper.

    python experiments/paper_experiments.py --out results

Writes results/results.json and one LaTeX table per file in results/.
Needs numpy, scipy and gcc. Timing numbers depend on the machine; the
accuracy numbers depend only on the fixed random seeds below.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fracmem import CompressedFractionalFilter as Filt  # noqa: E402
from fracmem.embedded import export_c  # noqa: E402
from fracmem.kernel import full_gl_derivative, gl_weights  # noqa: E402

ALPHA, H, L, P, J_MAX = 0.5, 0.01, 32, 16, 10_000
N_TRAIN, N_SEEDS = 8, 20
CLASSES = ("white", "walk", "sine", "step")
C_DIR = ROOT / "src" / "fracmem" / "embedded" / "c"


def signal(kind, seed, n, h=H):
    rng = np.random.default_rng(10_000 + seed)  # test seeds never used in training
    if kind == "white":
        return rng.standard_normal(n)
    if kind == "walk":
        return 0.01 * rng.standard_normal(n).cumsum()
    if kind == "sine":
        t = np.arange(n) * h
        return sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
                   for f in (0.1, 0.7, 2.3))
    if kind == "step":  # unit step at 10 % of the record; deterministic
        x = np.zeros(n)
        x[n // 10:] = 1.0
        return x
    raise ValueError(kind)


def train_set(seed, length):
    rng = np.random.default_rng(seed)
    return [0.01 * rng.standard_normal(length).cumsum() for _ in range(N_TRAIN)]


def fitted(seed, length, alpha=ALPHA, h=H, p=P):
    return Filt(alpha, h, L, p).fit(train_set(seed, length), j_max=J_MAX)


def rel_pct(y_hat, y):
    return float(100 * np.linalg.norm(y_hat - y) / np.linalg.norm(y))


def exact(x, alpha=ALPHA, h=H):
    return full_gl_derivative(x, alpha, h, gl_weights(alpha, len(x)))


def truncated(x, k, alpha=ALPHA, h=H):
    """Short-memory baseline: keep only the first k GL weights."""
    return np.convolve(x, gl_weights(alpha, k))[:len(x)] * h ** -alpha


def kernel_error_pct(f):
    """Largest relative error of c*lambda^m against w[L+m] over EVERY lag
    m = 0 .. J_MAX-L (analytic filter, c stored already scaled by h^-alpha)."""
    w = gl_weights(f.alpha, J_MAX + 1)
    m = np.arange(J_MAX - f.L + 1)
    approx = np.zeros(len(m))
    for lam, c in zip(f.lam, f.c * f.h ** f.alpha):
        approx += c * lam ** m
    err = np.abs(approx - w[f.L:]) / np.abs(w[f.L:])
    return float(100 * err.max()), float(100 * err[1:].max()), float(100 * np.median(err))


def stats(v):
    return {"median": float(np.median(v)), "max": float(np.max(v))}


# ---------------------------------------------------------------- accuracy
def accuracy_experiments():
    out = {}
    analytic = Filt.from_analytic(ALPHA, H, L, P, j_max=J_MAX)
    models = [(fitted(s, 3000), fitted(s, J_MAX)) for s in range(N_SEEDS)]
    out["reg_selected"] = {"T=3000": [m[0].reg_used for m in models],
                           "T=10000": [m[1].reg_used for m in models]}

    def evaluate(kind, n):
        res = {k: [] for k in ("trunc48", "trunc1000", "analytic", "fit3000", "fit10000")}
        for s, (f3, f10) in enumerate(models):
            x = signal(kind, s, n)
            y = exact(x)
            res["trunc48"].append(rel_pct(truncated(x, L + P), y))
            res["trunc1000"].append(rel_pct(truncated(x, 1000), y))
            res["analytic"].append(rel_pct(analytic.predict(x), y))
            res["fit3000"].append(rel_pct(f3.predict(x), y))
            res["fit10000"].append(rel_pct(f10.predict(x), y))
        return {k: stats(v) for k, v in res.items()}

    out["classes_10000"] = {k: evaluate(k, 10_000) for k in CLASSES}
    out["length_walk"] = {str(n): evaluate("walk", n) for n in (1000, 3000, 10_000, 30_000)}

    sweep = {}
    for p in (4, 8, 12, 16, 24, 32):
        fa = Filt.from_analytic(ALPHA, H, L, p, j_max=J_MAX)
        ea, ef = [], []
        for s in range(N_SEEDS):
            x = signal("walk", s, 10_000)
            y = exact(x)
            ea.append(rel_pct(fa.predict(x), y))
            ef.append(rel_pct(fitted(s, J_MAX, p=p).predict(x), y))
        mx, mx_after_0, med = kernel_error_pct(fa)
        sweep[str(p)] = {"kernel_max": mx, "kernel_max_m_ge_1": mx_after_0,
                         "kernel_median": med, "analytic": stats(ea), "fit10000": stats(ef)}
    out["p_sweep"] = sweep

    alphas = {}
    for a in (0.2, 0.5, 0.8):
        fa = Filt.from_analytic(a, H, L, P, j_max=J_MAX)
        res = {k: [] for k in ("trunc48", "analytic", "fit10000")}
        for s in range(N_SEEDS):
            x = signal("walk", s, 10_000)
            y = exact(x, a)
            res["trunc48"].append(rel_pct(truncated(x, L + P, a), y))
            res["analytic"].append(rel_pct(fa.predict(x), y))
            res["fit10000"].append(rel_pct(fitted(s, J_MAX, alpha=a).predict(x), y))
        alphas[str(a)] = {k: stats(v) for k, v in res.items()}
    out["alpha_sweep"] = alphas

    # streaming and batch paths must agree
    f = models[0][1]
    x = signal("walk", 0, 5000)
    f.reset_stream()
    stream = np.array([f.step(v) for v in x])
    batch = f.predict(x)
    out["stream_vs_batch_max_abs"] = float(np.max(np.abs(stream - batch)))
    return out


# ---------------------------------------------------------------- C and timing
MAIN_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "fracmemfilter.h"
extern FracmemFilter filt;
void filtSetup(void);
static float x[10000], y[10000];
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static float fw[10000], fb[10000];
int main(int argc, char **argv)
{
    int i, j, r, pos;
    FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
    if (!in || !out || fread(x, sizeof(float), 10000, in) != 10000) return 1;
    filtSetup();
    for (i = 0; i < 10000; i++) y[i] = fracmemStep(&filt, x[i]);
    fwrite(y, sizeof(float), 10000, out);
    fclose(out);
    if (argc < 4) return 0;
    volatile float sink = 0.0f;
    printf("%zu\n", sizeof(FracmemFilter));
    for (r = 0; r < 7; r++) {
        double t0 = now();
        for (j = 0; j < 500; j++) for (i = 0; i < 10000; i++) sink = fracmemStep(&filt, x[i]);
        printf("step %.6g\n", 5e6 / (now() - t0));
    }
    /* full convolution over a 10000-sample ring buffer, same float arithmetic */
    fw[0] = 1.0f;
    for (j = 1; j < 10000; j++) fw[j] = fw[j - 1] * (1.0f - 1.5f / j);
    pos = 0;
    for (r = 0; r < 7; r++) {
        double t0 = now();
        for (i = 0; i < 10000; i++) {
            float acc = 0.0f;
            int k, n1;
            fb[pos] = x[i];
            n1 = pos + 1;
            for (k = 0; k < n1; k++) acc += fw[k] * fb[pos - k];
            for (k = n1; k < 10000; k++) acc += fw[k] * fb[10000 + pos - k];
            sink = acc * 10.0f;
            pos = (pos + 1) % 10000;
        }
        printf("full %.6g\n", 1e4 / (now() - t0));
    }
    (void)sink;
    return 0;
}
"""


def run_c(filt, x, work, bench=False):
    work = Path(work)
    export_c(filt, str(work / "dev.c"))
    (work / "main.c").write_text(MAIN_C)
    subprocess.run(["gcc", "-std=c99", "-D_POSIX_C_SOURCE=199309L", "-O2", "-I", str(C_DIR),
                    str(work / "main.c"), str(work / "dev.c"), str(C_DIR / "fracmemfilter.c"),
                    "-o", str(work / "run")], check=True)
    x.astype(np.float32).tofile(work / "x.bin")
    cmd = [str(work / "run"), str(work / "x.bin"), str(work / "y.bin")]
    text = subprocess.run(cmd + (["bench"] if bench else []), check=True,
                          capture_output=True, text=True).stdout
    return np.fromfile(work / "y.bin", dtype=np.float32).astype(float), text


def c_experiments():
    out = {"precision": {}}
    with tempfile.TemporaryDirectory() as work:
        for h in (1.0, 0.1, 0.01, 0.001):
            row = {}
            x = signal("walk", 0, 10_000, h)
            y = exact(x, h=h)
            for name, f in (("analytic", Filt.from_analytic(ALPHA, h, L, P, j_max=J_MAX)),
                            ("fit10000", fitted(0, J_MAX, h=h))):
                yc, _ = run_c(f, x, work)
                row[name] = {"python_double": rel_pct(f.predict(x), y),
                             "c_float": rel_pct(yc, y)}
            out["precision"][str(h)] = row

        f = fitted(0, J_MAX)
        x = signal("walk", 0, 10_000)
        _, text = run_c(f, x, work, bench=True)
    lines = text.split("\n")
    out["state_struct_bytes"] = int(lines[0])
    rate = lambda tag: float(np.median([float(s.split()[1]) for s in lines if s.startswith(tag)]))
    out["throughput"] = {"c_filter": rate("step"), "c_full": rate("full")}

    def timed(fn, count):
        r = []
        for _ in range(7):
            t0 = time.perf_counter()
            fn()
            r.append(count / (time.perf_counter() - t0))
        return float(np.median(r))

    def stream():
        f.reset_stream()
        for v in x:
            f.step(v)

    long_x = np.tile(x, 10)
    w_rev = gl_weights(ALPHA, 10_000)[::-1].copy()

    def full_numpy():
        for _ in range(10_000):
            w_rev @ x

    out["throughput"].update(python_step=timed(stream, len(x)),
                             python_predict=timed(lambda: f.predict(long_x), len(long_x)),
                             python_full_numpy=timed(full_numpy, 10_000))
    return out


# ---------------------------------------------------------------- LaTeX
def num(v):
    if v == 0:
        return "exact"
    if v >= 100:
        return f"{v:.0f}"
    if v >= 1e-3:
        return f"{v:.3g}"
    mant, exp = f"{v:.1e}".split("e")
    return rf"${mant}\!\times\!10^{{{int(exp)}}}$"


def table(path, caption, label, header, rows, wide=False, group=""):
    env = "table*" if wide else "table"
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    path.write_text(
        f"\\begin{{{env}}}[t]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
        f"\\begin{{tabular}}{{l{'c' * (len(header) - 1)}}}\n\\toprule\n"
        + group + " & ".join(header) + " \\\\\n\\midrule\n" + body
        + f"\n\\bottomrule\n\\end{{tabular}}\n\\end{{{env}}}\n")


def write_tables(res, out):
    keys = ("trunc48", "trunc1000", "analytic", "fit3000", "fit10000")
    head = ["FIR 48", "FIR 1000", "Analytic", "Fit $T{=}3000$", "Fit $T{=}10^4$"]
    names = {"white": "White noise", "walk": "Random walk",
             "sine": "Sinusoid mixture", "step": "Unit step"}
    table(out / "tab_classes.tex",
          r"Median RelRMSE (\%) on Test Signals of $10^4$ Samples", "tab:classes",
          ["Signal class"] + head,
          [[names[k]] + [num(v[m]["median"]) for m in keys]
           for k, v in res["classes_10000"].items()], wide=True)
    table(out / "tab_length.tex",
          r"Median RelRMSE (\%) Versus Test Length, Random Walk", "tab:length",
          ["Test length"] + head,
          [[n] + [num(v[m]["median"]) for m in keys] for n, v in res["length_walk"].items()],
          wide=True)
    table(out / "tab_p.tex",
          r"Effect of the Number of Modes $p$", "tab:p",
          ["$p$", "all $n$", "$n{\\ge}1$", "Analytic", "Fit $T{=}10^4$"],
          [[p, num(v["kernel_max"]), num(v["kernel_max_m_ge_1"]),
            num(v["analytic"]["median"]), num(v["fit10000"]["median"])]
           for p, v in res["p_sweep"].items()],
          group=r" & \multicolumn{2}{c}{Max.\ kernel error (\%)} & "
                r"\multicolumn{2}{c}{Median RelRMSE (\%)} \\" "\n"
                r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" "\n")
    table(out / "tab_alpha.tex",
          r"Median RelRMSE (\%) Versus Order $\alpha$, Random Walk, $10^4$ Samples", "tab:alpha",
          [r"$\alpha$", "FIR 48", "Analytic", "Fit $T{=}10^4$"],
          [[a] + [num(v[m]["median"]) for m in ("trunc48", "analytic", "fit10000")]
           for a, v in res["alpha_sweep"].items()])
    table(out / "tab_precision.tex",
          r"RelRMSE (\%) of Double-Precision Python and Single-Precision C", "tab:precision",
          ["$h$", "Analytic, Py", "Analytic, C", "Fit, Py", "Fit, C"],
          [[h, num(v["analytic"]["python_double"]), num(v["analytic"]["c_float"]),
            num(v["fit10000"]["python_double"]), num(v["fit10000"]["c_float"])]
           for h, v in res["precision"].items()])
    t = res["throughput"]
    sci = lambda v: rf"${v / 10 ** int(np.log10(v)):.2f}\times 10^{{{int(np.log10(v))}}}$"
    table(out / "tab_speed.tex",
          "Median Throughput Over Seven Runs (Samples per Second)", "tab:speed",
          ["Implementation", "Throughput"],
          [["C filter, \\texttt{-O2}", sci(t["c_filter"])],
           ["C full convolution, $10^4$ taps", sci(t["c_full"])],
           [r"Python filter, \texttt{step()}", sci(t["python_step"])],
           [r"Python filter, \texttt{predict()}", sci(t["python_predict"])],
           ["NumPy full convolution, $10^4$ taps", sci(t["python_full_numpy"])]])


def machine():
    cpu = platform.processor()
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"cpu": cpu, "os": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "gcc": subprocess.run(["gcc", "-dumpfullversion"], capture_output=True,
                                  text=True).stdout.strip(),
            "load_average": os.getloadavg()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"machine": machine(),
           "config": {"alpha": ALPHA, "h": H, "L": L, "p": P, "j_max": J_MAX,
                      "n_train": N_TRAIN, "n_seeds": N_SEEDS}}
    res.update(c_experiments())      # timing first, while the machine is quiet
    res.update(accuracy_experiments())
    (out / "results.json").write_text(json.dumps(res, indent=2))
    write_tables(res, out)
    print(json.dumps(res, indent=1))
