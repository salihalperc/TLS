"""
scripts/make_poster_figures.py
Poster figures -> results/figures/poster/<name>.{svg,pdf,png} + <name>_caption.txt (one-sentence caption, then
the source file and key of every number shown). No training, no typed result numbers: every value goes through
Sources, which records where it came from. The only inference is models/cnn.pt on the one flow of ppi_example (CPU).

Inputs: results/verified_numbers.json (scripts/verify_report_numbers.py), results/cnn_per_day_test.json,
        results/archive_random_val/verified_numbers.json (archived random-validation run),
        results/predictions/cnn_seed1_preds.npz + results/processed/ (example flow),
        results/demo_live_diagnosis.json (git-ignored, aggregate live accuracy only; scripts/diagnose_live_pcap.py)
Run:    venv/bin/python scripts/make_poster_figures.py [name ...]     (default: all figures)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
OUT = "results/figures/poster"
VN = "results/verified_numbers.json"
ARCH = "results/archive_random_val/verified_numbers.json"
PER_DAY = "results/cnn_per_day_test.json"
LIVE = "results/demo_live_diagnosis.json"
PPI_CFG = "artifacts/ppi_config.json"
FEATS = "artifacts/feature_order.json"
META = "results/processed/meta.json"

# Okabe-Ito; one colour per model in every figure
COLOR = {"rf": "#E69F00", "mlp": "#56B4E9", "mlp_cnnsettings": "#0072B2", "cnn": "#009E73"}
NAME = {"rf": "RF", "mlp": "MLP final", "mlp_cnnsettings": "MLP ablation", "cnn": "CNN"}
# packet directions: Okabe-Ito hues that no model uses
C2S, S2C = "#D55E00", "#CC79A7"
INK, MUTED, GRID, NEUTRAL = "#222222", "#555555", "#DDDDDD", "#8C8C8C"
CM = 1 / 2.54
SIZE = (16 * CM, 11 * CM)
TICK, AXIS, LABEL = 14, 16, 14

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": LABEL, "axes.labelsize": AXIS, "xtick.labelsize": TICK, "ytick.labelsize": TICK,
    "legend.fontsize": TICK, "legend.frameon": False, "legend.handlelength": 1.2, "legend.columnspacing": 1.2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.axisbelow": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "hatch.linewidth": 1.5, "figure.constrained_layout.use": True,
    "pdf.fonttype": 42, "svg.hashsalt": "poster",
})
ERR = {"ecolor": INK, "elinewidth": 1.5, "capsize": 4, "capthick": 1.5}


def light(c, f=0.55):
    """Same hue, mixed with white (second, lighter bar of the same model)."""
    return tuple(1 - (1 - v) * (1 - f) for v in to_rgb(c))


class Sources:
    """Reads values by file + key path and records each one for the caption file."""
    _cache = {}

    def __init__(self):
        self.lines = []

    def get(self, file, key, note=""):
        if file not in self._cache:
            with open(file, encoding="utf-8") as f:
                self._cache[file] = json.load(f)
        v = self._cache[file]
        for k in key.split("."):
            v = v[k]
        self.add(v, file, key, note)
        return v

    def add(self, value, file, key, note=""):
        line = f"- {value} <- {file} : {key}" + (f" ({note})" if note else "")
        if line not in self.lines:
            self.lines.append(line)

    def mean_std(self, file, key):
        """(mean, sample std, n) of a multi-seed metric; std is None for a single number (one run)."""
        d = self._cache.get(file) or json.load(open(file, encoding="utf-8"))
        for k in key.split("."):
            d = d[k]
        if isinstance(d, dict):
            return tuple(self.get(file, f"{key}.{f}") for f in ("mean", "std_ddof1", "n_seeds"))
        return self.get(file, key), None, None


def save(fig, name, caption, src):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}.svg", metadata={"Date": None})
    fig.savefig(f"{OUT}/{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(f"{OUT}/{name}.png", dpi=300)
    plt.close(fig)
    with open(f"{OUT}/{name}_caption.txt", "w", encoding="utf-8") as f:
        f.write(caption + "\n\nSources (value <- file : key):\n" + "\n".join(src.lines) + "\n")
    print(f"{name}: {caption}")


def value_on_top(ax, x, y, text, err=None):
    ax.annotate(text, (x, y + (err or 0)), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                fontsize=LABEL)


# ---------------------------------------------------------------- 1
def main_results():
    s, w = Sources(), 0.38
    fig, ax = plt.subplots(figsize=SIZE)
    ticks = []
    for i, m in enumerate(COLOR):
        base = f"metrics_category_level.models.{m}"
        for dx, level, col in [(-w / 2, "service", COLOR[m]), (w / 2, "category", light(COLOR[m]))]:
            v, sd, n = s.mean_std(VN, f"{base}.{level}_test_macro_f1")
            ax.bar(i + dx, v, w - 0.03, color=col, yerr=sd, error_kw=ERR)
            value_on_top(ax, i + dx, v, f"{v:.2f}", sd)
        n = n or s.get(VN, f"{base}.n_runs")
        ticks.append(f"{NAME[m].replace(' ', chr(10))}\n(n={n})")
    n_ser = s.get(VN, "splits.num_classes")
    n_cat = s.get(VN, "metrics_category_level.n_categories_in_test")
    ax.set_xticks(range(len(ticks)), ticks)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Test macro-F1")
    ax.yaxis.grid(True)
    ax.tick_params(axis="x", length=0)
    fig.legend(handles=[Patch(color=NEUTRAL, label=f"{n_ser} services"),
                        Patch(color=light(NEUTRAL), label=f"{n_cat} categories")], loc="outside upper center", ncols=2)
    save(fig, "main_results",
         f"Test-week macro-F1 of the service-trained models on {n_ser} services (dark bars) and with the same "
         f"predictions mapped to {n_cat} categories (light bars); error bars are the sample standard deviation over "
         "n seeds (RF is a single run).", s)


# ---------------------------------------------------------------- 2
def ablation_waterfall():
    s = Sources()
    tot = {m: s.mean_std(VN, f"metrics.{m}.test_macro_f1") for m in ("mlp", "mlp_cnnsettings", "cnn")}
    d = "metrics.decomposition_test_macro_f1"
    step1 = s.get(VN, f"{d}.mlp_cnnsettings_minus_mlp_final_pp")
    step2 = s.get(VN, f"{d}.cnn_minus_mlp_cnnsettings_pp")
    fig, ax = plt.subplots(figsize=SIZE)
    rows = [("mlp", None), (step1, "mlp"), ("mlp_cnnsettings", None), (step2, "mlp_cnnsettings"), ("cnn", None)]
    labels = []
    for y, (item, start) in enumerate(rows):
        if start is None:
            v, sd, n = tot[item]
            ax.barh(y, v, 0.66, color=COLOR[item])
            ax.annotate(f"{v:.3f} ± {sd:.3f}", (v, y), xytext=(-8, 0), textcoords="offset points", ha="right",
                        va="center", fontsize=LABEL, color=INK if item == "mlp" else "white")
            labels.append(f"{NAME[item]} (n={n})")
        else:
            x0 = tot[start][0]
            ax.barh(y, item / 100, 0.66, left=x0, color=NEUTRAL)
            ax.annotate(f"+{item:.1f} pp", (x0 + item / 100, y), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=LABEL)
            labels.append("+ training settings" if start == "mlp" else "+ input and\narchitecture")
    for y, m in [(0, "mlp"), (1, "mlp_cnnsettings"), (2, "mlp_cnnsettings"), (3, "cnn")]:   # connectors
        ax.plot([tot[m][0]] * 2, [y + 0.33, y + 0.67], color=MUTED, lw=1.2)
    ax.set_yticks(range(len(rows)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Test macro-F1")
    ax.xaxis.grid(True)
    ax.tick_params(axis="y", length=0)
    fig.text(0.99, 0.985, "one-path decomposition, indicative", ha="right", va="top", fontsize=12, style="italic",
             color=MUTED)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.93))
    save(fig, "ablation_waterfall",
         f"Of the test macro-F1 gap between the final MLP and the CNN, {step1:.1f} pp come from the CNN's training "
         f"settings and {step2:.1f} pp from input and architecture together (one-path decomposition, indicative; "
         "values: mean ± sample standard deviation over n seeds).", s)


# ---------------------------------------------------------------- 3
def chrono_validation():
    s, w = Sources(), 0.38
    fig, ax = plt.subplots(figsize=SIZE)
    ticks, drops = [], {}
    for i, m in enumerate(("rf", "mlp", "cnn")):
        for dx, file, col, hatch in [(-w / 2, ARCH, light(COLOR[m]), "//"), (w / 2, VN, COLOR[m], None)]:
            v = s.get(file, f"metrics.{m}.val_to_test_drop_pp")
            sd, n = None, 1
            if m != "rf":
                va, te = (np.array(s.get(file, f"metrics.{m}.{k}_macro_f1.per_seed")) for k in ("val", "test"))
                per_seed = (va - te) * 100
                assert abs(per_seed.mean() - v) < 1e-9
                sd, n = per_seed.std(ddof=1), len(per_seed)
                s.add(f"{sd:.4f}", file, f"metrics.{m}.{{val,test}}_macro_f1.per_seed",
                      "computed: sample std of the per-seed val - test difference, pp")
            else:
                s.get(file, "metrics.rf.n_runs")
            ax.bar(i + dx, v, w - 0.03, color=col, hatch=hatch, edgecolor="white", linewidth=0, yerr=sd, error_kw=ERR)
            value_on_top(ax, i + dx, v, f"{v:.1f}", sd)
            drops[m, file] = v
        ticks.append(f"{NAME[m]}\n(n={n})")
    ax.set_xticks(range(len(ticks)), ticks)
    ax.set_ylim(0, 4)
    ax.set_ylabel("Val → test macro-F1\ndrop (pp)")
    ax.yaxis.grid(True)
    ax.tick_params(axis="x", length=0)
    fig.legend(handles=[Patch(facecolor=light(NEUTRAL), edgecolor="white", linewidth=0, hatch="//",
                              label="random val. (archived)"),
                        Patch(color=NEUTRAL, label="chronological val.")], loc="outside upper center", ncols=2)
    way = {m: "smaller" if drops[m, VN] < drops[m, ARCH] else "larger" for m in ("rf", "mlp", "cnn")}
    save(fig, "chrono_validation",
         "Drop in macro-F1 from validation to the test week with the archived random validation split and with "
         f"chronological validation: {way['rf']} for RF, {way['mlp']} for the MLP and {way['cnn']} for the CNN "
         "(two separate runs with different training subsets, so not a controlled comparison; error bars: sample "
         "standard deviation of the per-seed drop).", s)


# ---------------------------------------------------------------- 4
def per_day():
    s = Sources()
    days = sorted(json.load(open(PER_DAY, encoding="utf-8"))["days"])
    wk = [s.get(PER_DAY, f"days.{d}.weekday") for d in days]
    common = s.get(VN, "cnn_per_day.n_classes_present_all_days")
    acc = [s.mean_std(PER_DAY, f"days.{d}.accuracy") for d in days]
    f1 = [s.mean_std(VN, f"cnn_per_day.days.{d}.macro_f1_common_classes") for d in days]
    n = acc[0][2]
    fig, ax = plt.subplots(figsize=SIZE)
    x = np.arange(len(days))
    for data, style, mk, face, lab in [(acc, "--", "s", "white", "accuracy"),
                                       (f1, "-", "o", COLOR["cnn"], f"macro-F1 ({common} classes)")]:
        y, sd = [a[0] for a in data], [a[1] for a in data]
        ax.errorbar(x, y, yerr=sd, fmt="none", ecolor=COLOR["cnn"], elinewidth=1.5, capsize=4, capthick=1.5)
        ax.plot(x, y, color=COLOR["cnn"], ls=style, lw=2.5, marker=mk, ms=9, mfc=face, mew=2, label=lab)
    for data in (acc, f1):
        for i in (0, len(days) - 1):
            value_on_top(ax, i, data[i][0], f"{data[i][0]:.2f}", data[i][1])
    ax.set_xticks(x, wk)
    ax.set_xlim(-0.4, len(days) - 0.6)
    y0 = 0.80
    ax.set_ylim(y0, 0.94)
    ax.text(0.015, 0.03, f"y-axis starts at {y0:.2f}", transform=ax.transAxes, ha="left", va="bottom", fontsize=12,
            style="italic", color=MUTED)
    ax.set_yticks([0.80, 0.84, 0.88, 0.92])
    ax.set_xlabel("Test week day")
    ax.set_ylabel(f"CNN score (n={n})")
    ax.yaxis.grid(True)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=2, handletextpad=0.5)
    save(fig, "per_day",
         f"CNN accuracy and macro-F1 over the {common} classes present on every day, per day of the test week "
         f"(mean ± sample standard deviation, n={n} seeds; the y-axis starts at {y0:.2f}).", s)


# ---------------------------------------------------------------- 5
def wilson(k, n, z=1.959963984540054):
    """95 % Wilson score interval of k successes in n trials (z = 97.5 % normal quantile)."""
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def offline_vs_live():
    s, w = Sources(), 0.38
    k, lk = "cnn_demo_model_test_topk", "accuracy.all_comparable"
    n_off, n_live = s.get(VN, f"{k}.n"), s.get(LIVE, f"{lk}.n")
    year = s.get(LIVE, "created")[:4]
    fig, ax = plt.subplots(figsize=SIZE)
    val, ci, off_half = {}, {}, []
    for i, t in enumerate(("top1", "top3")):
        val[t] = off, live = s.get(VN, f"{k}.{t}_accuracy"), s.get(LIVE, f"{lk}.{t}_acc")
        ax.bar(i - w / 2, off * 100, w - 0.03, color=COLOR["cnn"])
        ci[t] = lo, hi = wilson(s.get(LIVE, f"{lk}.{t}"), n_live)
        s.add(f"{lo:.4f}-{hi:.4f}", LIVE, f"{lk}.{t}, {lk}.n", "computed: 95% Wilson interval")
        olo, ohi = wilson(s.get(VN, f"{k}.{t}_correct"), n_off)
        s.add(f"{olo:.4f}-{ohi:.4f}", VN, f"{k}.{t}_correct, {k}.n", "computed: 95% Wilson interval, not drawn")
        off_half.append((ohi - olo) / 2)
        ax.bar(i + w / 2, live * 100, w - 0.03, color=light(COLOR["cnn"]), hatch="//", edgecolor="white", linewidth=0,
               yerr=[[(live - lo) * 100], [(hi - live) * 100]], error_kw=ERR)
        value_on_top(ax, i - w / 2, off * 100, f"{off:.1%}")
        value_on_top(ax, i + w / 2, hi * 100, f"{live:.1%}")
    ax.set_xticks([0, 1], ["Top-1", "Top-3"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("CNN accuracy (%)")
    ax.yaxis.grid(True)
    ax.tick_params(axis="x", length=0)
    test_year = s.get(META, "test_dates")[0][:4]
    live_label = f"own traffic, {year}, SNI reference label, n={n_live}"
    fig.legend(handles=[Patch(color=COLOR["cnn"], label=f"offline test set, {test_year}, dataset label, n={n_off:,}"),
                        Patch(facecolor=light(COLOR["cnn"]), edgecolor="white", linewidth=0, hatch="//",
                              label=live_label)], loc="outside upper left", ncols=1)
    save(fig, "offline_vs_live",
         f"The demo CNN (seed 1) reaches {val['top1'][0]:.1%} top-1 and {val['top3'][0]:.1%} top-3 accuracy on the "
         f"{test_year} test set (dataset labels, n={n_off:,}) but only {val['top1'][1]:.1%} (95% CI "
         f"{ci['top1'][0]:.1%}–{ci['top1'][1]:.1%}) and {val['top3'][1]:.1%} ({ci['top3'][0]:.1%}–{ci['top3'][1]:.1%}) "
         f"on {n_live} flows of one recording of own traffic in {year} with an SNI reference label (error bars: 95% "
         f"Wilson intervals; the offline intervals are negligible, at most ±{max(off_half) * 100:.2f} pp, and not "
         "drawn).", s)


# ---------------------------------------------------------------- 6
def cnn_probabilities(x):
    """Softmax output of the demo model for one (3, L) PPI tensor, CPU."""
    import torch
    sys.path.insert(0, "src")
    from models import PacketCNN1D
    ck = torch.load("models/cnn.pt", map_location="cpu")
    net = PacketCNN1D(ck["config"]["in_channels"], ck["config"]["num_classes"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(x[None], dtype=torch.float32)).softmax(1)[0].numpy()


def ppi_example(service="youtube"):
    s = Sources()
    cfg = json.load(open(PPI_CFG, encoding="utf-8"))
    L, div = s.get(PPI_CFG, "seq_len"), s.get(PPI_CFG, "size_divisor")
    ch = {c: cfg["channel_order"].index(c) for c in cfg["channel_order"]}
    names = json.load(open(META, encoding="utf-8"))["class_names"]
    cls = names.index(service)
    with np.load("results/predictions/cnn_seed1_preds.npz") as p:
        ok = (p["y_test_true"] == cls) & (p["y_test_pred"] == cls)
    with np.load("results/processed/test_data.npz") as z:
        X = z["X_ppi"]
    # deterministic choice: first correctly classified flow of the service that fills all packet positions
    row = int(np.flatnonzero(ok & (X[:, ch["direction"]] != 0).all(axis=1))[0])
    x = X[row]
    d, size, ipt = x[ch["direction"]], np.rint(x[ch["size"]] * div), x[ch["ipt"]]
    s.add(f"packet sizes, directions, log1p(IPT) of stored test row {row}", "results/processed/test_data.npz",
          f"X_ppi[{row}]", f"size x {div}; first '{service}' row with y_test_true == y_test_pred in "
          f"results/predictions/cnn_seed1_preds.npz and all {L} positions filled")
    prob = cnn_probabilities(x)
    pred, p_top = names[int(prob.argmax())], float(prob.max())
    assert pred == service
    s.add(f"{pred}, p = {p_top:.4f}", "models/cnn.pt", f"softmax top-1 for X_ppi[{row}]", "fresh CPU inference")
    pos, up = np.arange(1, L + 1), d > 0
    fig, (a, b) = plt.subplots(2, 1, figsize=SIZE, sharex=True, height_ratios=[1.35, 1])
    for m, sign, col in [(up, 1, C2S), (~up, -1, S2C)]:
        a.bar(pos[m], sign * size[m], 0.8, color=col)
        b.bar(pos[m], ipt[m], 0.8, color=col)
    a.axhline(0, color=MUTED, lw=1)
    a.set_ylim(-1600, 1600)
    a.set_yticks([-1000, 0, 1000], ["−1000", "0", "1000"])
    a.set_ylabel("Payload\n(bytes)")
    a.text(13.7, -1000, f"CNN: {pred}, p = {p_top:.2f}", ha="center", va="center", fontsize=LABEL, weight="bold",
           bbox={"fc": "white", "ec": "none", "pad": 3})
    b.set_ylabel("log1p(IPT)")
    b.set_ylim(0, None)
    b.set_xlabel("Payload packet index")
    b.set_xticks([1, *range(5, L + 1, 5)])
    b.set_xlim(0.3, L + 0.7)
    for ax in (a, b):
        ax.yaxis.grid(True)
    a.tick_params(axis="x", length=0)
    fig.align_ylabels()
    fig.legend(handles=[Patch(color=C2S, label="client → server (up)"), Patch(color=S2C, label="server → client (down)")],
               loc="outside upper center", ncols=2, handletextpad=0.5)
    save(fig, "ppi_example",
         f"CNN input of one test-set {service} flow, correctly classified with p = {p_top:.2f}: payload size (client up, server "
         f"down) and log1p of the inter-packet time (IPT, in ms) for the first {L} payload packets.", s)


# ---------------------------------------------------------------- 7
@plt.rc_context({"figure.constrained_layout.use": False})     # free-form axes, no layout engine
def pipeline():
    s = Sources()
    channels = s.get(PPI_CFG, "channel_order", "count = PPI rows")
    L = s.get(PPI_CFG, "seq_len")
    n_feat = len(json.load(open(FEATS, encoding="utf-8")))
    s.add(n_feat, FEATS, "(length of the list)")
    W, H = 32, 15                                           # cm; wide: five stages at >= 14 pt do not fit 16 cm
    fig = plt.figure(figsize=(W * CM, H * CM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis("off")

    def box(x, y, w, h, title, sub=None, fc="#F2F2F2", ec=MUTED, tc=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.25", fc=fc, ec=ec, lw=1.8))
        cy = y + h / 2
        ax.text(x + w / 2, cy + (0.42 if sub else 0), title, ha="center", va="center", fontsize=17, weight="bold", color=tc)
        if sub:
            ax.text(x + w / 2, cy - 0.5, sub, ha="center", va="center", fontsize=14, color=tc)

    def arrow(p, q, color=INK):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=20, lw=2, color=color, shrinkA=0, shrinkB=0))

    def lane(y, h, title):
        ax.add_patch(FancyBboxPatch((0.3, y), W - 0.6, h, boxstyle="round,pad=0,rounding_size=0.3", fc="#FAFAFA",
                                    ec=GRID, lw=1.5))
        ax.text(0.9, y + h - 0.75, title, ha="left", va="center", fontsize=17, weight="bold")

    def model(x, y, m, lab):
        box(x, y, 3.6, 1.6, lab, fc=COLOR[m], ec=COLOR[m], tc="white" if m == "cnn" else INK)

    ppi = (f"PPI {len(channels)} × {L}", "IPT, direction, size")
    # docs/demo_design.md section 0: the CNN is the only live model; MLP and RF are evaluated offline only
    lane(6.9, 7.8, "Live demo")
    y, mid = 10.4, 11.5
    box(0.9, y, 4.4, 2.2, "Packets", "dumpcap")
    box(6.9, y, 5.0, 2.2, "Flow assembler", "TCP flows")
    box(13.5, y, 5.2, 2.2, *ppi)
    model(20.3, mid - 0.8, "cnn", "CNN")
    box(25.5, y, 5.6, 2.2, "Top-3 services", "web UI")
    for x0, x1 in [(5.3, 6.9), (11.9, 13.5), (18.7, 20.3), (23.9, 25.5)]:
        arrow((x0, mid), (x1, mid))
    # reference label: dashed side path that bypasses the model
    dash = {"ls": (0, (5, 3)), "lw": 2, "color": MUTED}
    ax.plot([9.4, 9.4, 28.3, 28.3], [y, 8.2, 8.2, y - 0.5], **dash)
    ax.add_patch(FancyArrowPatch((28.3, y - 0.6), (28.3, y), arrowstyle="-|>", mutation_scale=20, lw=2, color=MUTED,
                                 shrinkA=0, shrinkB=0))
    ax.text(18.85, 8.2, "SNI: reference label only, never a model input", ha="center", va="center", fontsize=15,
            style="italic", color=INK, bbox={"fc": "#FAFAFA", "ec": "none", "pad": 4})

    lane(0.3, 6.2, "Offline evaluation (CESNET-TLS22)")
    box(1.6, 1.6, 5.2, 2.2, *ppi)
    model(8.8, 1.9, "cnn", "CNN")
    arrow((6.8, 2.7), (8.8, 2.7))
    box(17.6, 1.6, 5.2, 2.2, f"{n_feat} flow stats", "bytes, packets, …")
    model(25.5, 3.1, "mlp", "MLP")
    model(25.5, 0.8, "rf", "RF")
    arrow((22.8, 3.0), (25.5, 3.9))
    arrow((22.8, 2.4), (25.5, 1.6))
    save(fig, "pipeline",
         f"In the live demo, captured packets are assembled into flows whose {len(channels)} × {L} packet sequence (PPI) "
         "the CNN classifies into top-3 services in the web UI, with the SNI as reference label only and never as a model "
         f"input; offline, on CESNET-TLS22, the CNN (PPI) is compared with the MLP and RF ({n_feat} flow statistics).", s)


FIGURES = {f.__name__: f for f in (main_results, ablation_waterfall, chrono_validation, per_day, offline_vs_live,
                                   ppi_example, pipeline)}

if __name__ == "__main__":
    for fig_name in sys.argv[1:] or FIGURES:
        FIGURES[fig_name]()
