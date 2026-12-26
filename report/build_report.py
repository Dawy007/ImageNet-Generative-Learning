"""Build report/milestone2_report.pdf from report/milestone2_report.md.

    python -m pip install markdown weasyprint
    python report/build_report.py

The text is Markdown. Two marks are replaced here, so no table is typed by hand:
  {{table NAME}}                 a table made from the CSV files in results/tables (functions below)
  {{figure FILE | width | caption}}   a numbered figure from results/figures
"""
from __future__ import annotations

import csv
import html
import json
import re
import tempfile
from pathlib import Path

import markdown
from PIL import Image
from weasyprint import HTML

ROOT = Path(__file__).resolve().parents[1]
TABLES, FIGURES = ROOT / "results/tables", ROOT / "results/figures"


def rows(name: str) -> list[dict]:
    with (TABLES / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def pct(v, digits=1):
    return f"{100 * float(v):.{digits}f}" if v not in ("", None) else "–"


def num(v, digits=0):
    return f"{float(v):,.{digits}f}" if v not in ("", None) else "–"


def pm(r, key, digits=1):
    return f"{pct(r[key + '_mean'], digits)}\u00a0±\u00a0{pct(r[key + '_std'], digits)}"


def duration(v):
    if v in ("", None):
        return "not recorded"
    s = float(v)
    return f"{s:.0f} s" if s < 120 else f"{s / 60:.0f} min" if s < 5400 else f"{s / 3600:.1f} h"


def table(head: list[str], body: list[list], best: int | None = None) -> str:
    text = "<table><thead><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"
    for i, line in enumerate(body):
        text += f"<tr{' class=best' if i == best else ''}>" + "".join(f"<td>{html.escape(str(c), quote=False)}</td>" for c in line) + "</tr>"
    return text + "</tbody></table>"


NAMES = {"grid_gaussian_z256_b1": "VAE", "vaegan_final": "VAE-GAN (final)", "vae_control": "VAE, residual, no discriminator",
         "resnet": "Best classifier (ResNet64)", "fine_tuned_vae_encoder": "Fine-tuned VAE encoder"}


def t_dataset():
    return table(["Label", "Class", "WordNet ID", "TRAIN", "VAL", "TEST"],
                 [[r["local_label"], r["name"], w, r["train"], r["val"], r["test"]] for r, w in zip(rows("table_1_1_dataset.csv"), (
                     "n07717410 n04326547 n03983396 n01631663 n03384352 n03047690 n02107574 n02107312 n01945685 n01734418").split())])


def t_autoencoder():
    body = rows("../ae/tables/table_1_2_autoencoder.csv")
    names = {"ae_z64": "default", "ae_z16": "smaller code", "ae_z256": "larger code", "ae_z64_denoise": "denoising"}
    return table(["Run", "Change", "Code size", "VAL MSE per pixel", "Weights", "Training", "GPU memory"],
                 [[r["run"], names[r["run"]], r["latent_dim"], num(r["val_mse_per_pixel"], 4), num(r["parameters"]), f"{num(r['training_time_s'])} s", num(r["peak_gpu_mem_mb"]) + " MB"]
                  for r in body], [r["chosen"] for r in body].index("True"))


M1_NAMES = {"linear_probe": "Linear probe", "mlp_probe": "MLP probe", "fine_tuned_encoder": "Fine-tuned encoder", "supervised_encoder": "Supervised baseline",
            "pretrained_resnet18": "Pretrained ResNet-18 (reference)"}


def t_m1_classifiers():
    data = {r["run_id"]: r for r in rows("table_1_3_classifiers.csv")}
    return table(["Model", "VAL acc. %", "VAL F1 %", "TEST acc. %", "TEST F1 %", "Weights trained", "Training", "ms / image", "GPU memory"],
                 [[label, pct(data[k]["val_accuracy"]), pct(data[k]["val_macro_f1"]), pct(data[k]["test_accuracy"]), pct(data[k]["test_macro_f1"]), num(data[k]["parameters"]),
                   duration(data[k]["training_time_s"]), num(data[k]["inference_ms_per_image"], 2), (num(data[k]["peak_gpu_mem_mb"]) + " MB") if data[k]["peak_gpu_mem_mb"] else "not recorded"]
                  for k, label in M1_NAMES.items()], 3)


def t_label_efficiency():
    data = {r["model"]: r for r in rows("table_1_4_label_efficiency.csv")}
    body = []
    for k, label in M1_NAMES.items():
        if k in data:
            r = data[k]
            body.append([label, *(pm(r, f"label10_{m}") for m in ("val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1")), pct(r["full_val_macro_f1"]), pct(r["full_test_macro_f1"])])
    return table(["Model", "VAL acc. %", "VAL F1 %", "TEST acc. %", "TEST F1 %", "All labels: VAL F1 %", "All labels: TEST F1 %"], body)


def t_vae_grid():
    body = [r for r in rows("../local_vae/runs/grid_comparison.csv") if r["reconstruction_method"] == "gaussian"]
    return table(["Code size", "β", "MSE per pixel", "Reconstruction", "KL", "Negative ELBO (β = 1)", "Active numbers", "Training"],
                 [[r["latent_dim"], f"{float(r['beta']):g}", num(r["val_mse_per_pixel"], 4), num(r["val_reconstruction"], 1), num(r["val_kl"], 1), num(r["val_objective_beta1"], 1), r["active_units"], duration(r["training_time_s"])]
                  for r in body], [r["run_id"] for r in body].index("grid_gaussian_z256_b1"))


def t_ae_vs_vae():
    label = {"ae": "Plain autoencoder", "vae": "VAE"}
    return table(["Model", "VAL error per pixel", "Spread of the codes, median (range)", "FID, N(0, I)", "FID, fitted Gaussian", "FID, one per class", "Classifier agreement %"],
                 [[label[r["model"]], num(r["val_mse_per_pixel"], 4), f"{num(r['code_std_median'], 2)} ({num(r['code_std_min'], 2)} to {num(r['code_std_max'], 2)})", num(r["fid_standard_normal"], 1), num(r["fid_fitted_gaussian"], 1),
                   num(r["fid_class_conditional"], 1), pct(r["classifier_agreement"])] for r in rows("autoencoder_vs_vae.csv")])


def t_team():
    """The five members of report/members.csv; the empty cells are filled in by the team."""
    with (ROOT / "report/members.csv").open(newline="", encoding="utf-8") as stream:
        people = list(csv.DictReader(stream))
    return table(["Member", "ID", "Contribution"], [[p["member"], p["id"], p["contribution"]] for p in people]).replace("<table>", "<table class=team>")


def t_neighbours():
    data = rows("autoencoder_latent_neighbours.csv")
    return table(["", *(r["class"] for r in data)], [[r["class"], *(num(100 * float(v)) for k, v in r.items() if k != "class")] for r in data])


def t_m1_trials():
    body = []
    for r in rows("probe_hyperparameter_trials.csv"):
        body.append([M1_NAMES[r["model"]], f"lr {r['learning_rate']}, weight decay {r['weight_decay']}" + (f", {r['hidden_dim']} hidden units" if r["hidden_dim"] else ""), r])
    for r in rows("finetune_hyperparameter_trials.csv"):
        body.append(["Fine-tuned encoder", f"lr encoder {r['encoder_lr']}, head {r['head_lr']}, weight decay {r['weight_decay']}", r])
    for r in rows("supervised_hyperparameter_trials.csv"):
        body.append(["Supervised baseline", f"lr {r['lr']}, weight decay {r['weight_decay']}", r])
    return table(["Model", "Setting", "Best step", "VAL acc. %", "VAL F1 %", ""],
                 [[m, t, num(r["best_step"]), pct(r["val_accuracy"]), pct(r["val_macro_f1"]), "chosen" if r["selected"] == "True" else ""] for m, t, r in body])


def t_m1_per_class():
    with (TABLES / "table_1_3_test_confusion_matrix.csv").open() as stream:
        m = [[int(float(v)) for v in line] for line in csv.reader(stream)]
    body = []
    for i, r in enumerate(rows("table_1_1_dataset.csv")):
        hit, asked, true = m[i][i], sum(line[i] for line in m), sum(m[i])
        body.append([r["name"], f"{hit} of {true}", pct(hit / true), pct(hit / asked), pct(2 * hit / (asked + true))])
    return table(["Class", "Correct", "Recall %", "Precision %", "F1 %"], body)


def t_vae_grid_other():
    body = [r for r in rows("../local_vae/runs/grid_comparison.csv") if r["reconstruction_method"] != "gaussian"]
    names = {"laplace": "Laplace", "mse": "squared error"}
    return table(["Loss", "Code size", "β", "MSE per pixel", "Reconstruction", "KL", "Negative ELBO (β = 1)", "Active numbers"],
                 [[names[r["reconstruction_method"]], r["latent_dim"], f"{float(r['beta']):g}", num(r["val_mse_per_pixel"], 4), num(r["val_reconstruction"], 1), num(r["val_kl"], 1),
                   num(r["val_objective_beta1"], 1), r["active_units"]] for r in body])


def t_code_distances():
    return table(["Codes", "Distance to the mean code", "Distance between two codes", "Distance to the nearest TRAIN code", "RMSE between two decoded images"],
                 [[r["codes"], num(r["distance_to_mean_code"], 1), num(r["distance_between_codes"], 1), num(r["distance_to_nearest_train_code"], 1), num(r["rmse_between_decoded_images"], 3)]
                  for r in rows("latent_code_distances_grid_gaussian_z256_b1.csv")])


def t_held_out():
    show = lambda v: v if v == "not usable" else num(v, 1)  # noqa: E731
    return table(["Model of each class", "All TRAIN labels", "Labelled 10 %"],
                 [[r["model_of_each_class"], show(r["all TRAIN labels"]), show(r["labelled 10 %"])] for r in rows("latent_held_out_likelihood_grid_gaussian_z256_b1.csv")])


def t_covariance_images():
    groups: dict[str, list] = {}
    for r in rows("latent_covariance_images_grid_gaussian_z256_b1.csv"):
        groups.setdefault(r["covariance"], []).append(r)
    mean = lambda g, k: sum(float(r[k]) for r in g) / len(g)  # noqa: E731
    return table(["Covariance", "FID (mean of 3 draws)", "Classifier agreement %"], [[k, num(mean(g, "fid"), 1), pct(mean(g, "classifier_agreement"))] for k, g in groups.items()])


def t_resnet_per_class():
    body = [r for r in rows("resnet_answers_percent.csv") if r["images"] == "real VAL images"]
    names = [r["class"] for r in body]
    out = []
    for r in body:
        wrong = max((n for n in names if n != r["class"]), key=lambda n: float(r[n]))
        own = float(r[r["class"]])
        out.append([r["class"], num(own, 1), num(100 * own / sum(float(q[r["class"]]) for q in body), 1), f"{wrong} ({num(r[wrong], 1)} %)"])
    return table(["Class", "Recall %", "Precision %", "Most frequent wrong answer"], out)


def t_discriminator_check():
    return table(["Discriminator", "Spectral norm", "Learning rate", "Augmentation", "Loss", "Accuracy, steps 1-50 %", "Accuracy, steps 201-250 %"],
                 [[{"dcgan": "slide 32"}.get(r["discriminator"], r["discriminator"]), "yes" if r["spectral_norm"] == "True" else "no", r["learning_rate"], r["augmentation"], r["loss"],
                   pct(r["accuracy_steps_1_50"]), pct(r["accuracy_steps_201_250"])] for r in rows("vaegan_discriminator_check.csv")])


def t_step5_images():
    return table(["Class", "Generated images", "Recognised as this class %"], [[r["class"], r["generated_images"], pct(r["agreement"])] for r in rows("usefulness_image_agreement.csv")], 10)


def t_step5_seeds():
    body = []
    for path in sorted((ROOT / "results/runs/m2_usefulness").glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        m = r["metrics"]
        body.append((r["config"]["model"] != "resnet", r["config"]["synthetic_ratio"], r["seed"],
                     [NAMES[r["config"]["model"]], f"{r['config']['synthetic_ratio']:g}", r["seed"], num(m["best_step"]), pct(m["val_accuracy"]), pct(m["val_macro_f1"]), pct(m["test_accuracy"]), pct(m["test_macro_f1"])]))
    return table(["Model", "Ratio", "Seed", "Best step", "VAL acc. %", "VAL F1 %", "TEST acc. %", "TEST F1 %"], [b[3] for b in sorted(body, key=lambda b: b[:3])])


def t_checkpoints():
    return table(["Checkpoint", "Evaluated on", "SHA-256 (first 16 characters)"], [[r["checkpoint_id"], r["split_evaluation"], r["sha256"][:16]] for r in rows("../checkpoints.csv") if not r["checkpoint_id"].startswith("step5_")])


def t_classifiers():
    return table(["Model", "VAL acc. %", "VAL F1 %", "TEST acc. %", "TEST F1 %", "Weights", "Training", "ms / image", "GPU memory", "GPU"],
                 [[r["model"], pct(r["val_accuracy"]), pct(r["val_macro_f1"]), pct(r["test_accuracy"]), pct(r["test_macro_f1"]), num(r["parameters"]),
                   duration(r["training_time_s"]), num(r["inference_ms_per_image"], 2), (num(r["peak_gpu_mem_mb"]) + " MB") if r["peak_gpu_mem_mb"] else "not recorded",
                   r["gpu"].replace("NVIDIA GeForce ", "").replace("Tesla ", "")] for r in rows("table_2_1_classifiers.csv")], 0)


def t_trials_classifiers():
    body = []
    for name, label in (("resnet", "ResNet64"), ("efficientnet", "EfficientNet64"), ("vit", "ViT64")):
        for r in rows(f"m2_{name}_trials.csv"):
            body.append([label, r["learning_rate"], r["weight_decay"], r["dropout"], pct(r["val_accuracy"]), pct(r["val_macro_f1"]), "chosen" if r["selected"] == "True" else ""])
    return table(["Network", "Learning rate", "Weight decay", "Dropout", "VAL acc. %", "VAL F1 %", ""], body)


def t_optimizers():
    body = []
    for r in rows("table_2_2_optimizers.csv"):
        spread = r["val_accuracy_std"] != ""
        body.append([r["optimizer"], r["best_lr"], pct(r["val_accuracy"]) + (f" ± {pct(r['val_accuracy_std'])}" if spread else ""),
                     pct(r["val_macro_f1"]) + (f" ± {pct(r['val_macro_f1_std'])}" if spread else ""), num(r["steps_to_90pct_val_acc"]),
                     pct(r["lr_sensitivity_f1_range"]), duration(r["training_time_s"]), pct(r["test_accuracy"]), pct(r["test_macro_f1"])])
    return table(["Optimiser", "Best lr", "VAL acc. %", "VAL F1 %", "Steps to 90 %", "F1 range over lr", "Training", "TEST acc. %", "TEST F1 %"], body, 0)


def t_optimizer_grid():
    return table(["Optimiser", "Learning rate", "VAL acc. %", "VAL F1 %", "Best step", "Steps to 90 %"],
                 [[r["display_name"], r["learning_rate"], pct(r["val_accuracy"]), pct(r["val_macro_f1"]), num(r["best_step"]), num(r["steps_to_90pct_val_acc"])]
                  for r in rows("m2_optimizer_grid_15runs.csv")])


def t_generation():
    order = {"grid_gaussian_z256_b1": 0, "vae_control": 1, "vaegan_final": 2}
    body = sorted(rows("table_2_3_generation.csv"), key=lambda r: order.get(r["generator"], 9))
    return table(["Generator", "FID, fitted Gaussian", "FID, one per class", "FID, N(0, I)", "Classifier agreement %", "VAL error per pixel", "Training"],
                 [[NAMES.get(r["generator"], r["generator"]), num(r["fid_fitted_gaussian"], 1), num(r["fid_class_conditional"], 1), num(r["fid_standard_normal"], 1),
                   pct(r["classifier_agreement"]), num(r["val_mse_per_pixel"], 4), duration(r["training_time_s"])] for r in body], len(body) - 1)


def t_fid_kid():
    kinds = {"standard_normal": "N(0, I)", "fitted_gaussian": "fitted Gaussian", "class_conditional": "one Gaussian per class"}
    return table(["Generator", "Codes", "FID", "KID x 1000", "Agreement %"],
                 [[NAMES.get(r["generator"], r["generator"]), kinds[r["codes"]], num(r["fid"], 1), f"{1000 * float(r['kid']):.1f} ± {1000 * float(r['kid_std']):.1f}",
                   pct(r["classifier_agreement"])] for r in rows("generation_fid_kid_10000.csv")])


def t_by_class():
    a, b = (rows(f"generation_by_class_{g}.csv") for g in ("grid_gaussian_z256_b1", "vaegan_final"))
    return table(["Requested class", "VAE agreement %", "VAE-GAN agreement %", "VAE closest TRAIN image", "VAE-GAN closest TRAIN image"],
                 [[x["class"], pct(x["classifier_agreement"]), pct(y["classifier_agreement"]), num(x["closest_train_rmse"], 3), num(y["closest_train_rmse"], 3)] for x, y in zip(a, b)])


def t_vaegan_trials():
    return table(["Run", "Networks", "Discriminator", "Spectral norm", "λ adv", "λ feat", "Steps", "Best FID", "Last FID", "VAL error", "Spread", "D acc. %"],
                 [[r["run_id"].replace("vaegan_", "").replace("_", " "), {"m1": "original VAE"}.get(r["networks"], r["networks"]), {"dcgan": "slide 32, ", "none": "–"}.get(r["discriminator"], r["discriminator"] + ", ") + r["loss"], "yes" if r["spectral_norm"] == "True" else "no" if r["loss"] else "–",
                   r["lambda_adv"], r["lambda_feature"], num(r["steps"]), num(r["best_fid"], 1), num(r["last_fid"], 1), num(r["val_mse_per_pixel"], 4),
                   num(r["sample_spread"], 2), pct(r["last_d_accuracy"], 0)] for r in rows("vaegan_trials.csv")], len(rows("vaegan_trials.csv")) - 1)


def t_probe():
    return table(["Frozen encoder", "VAL acc. %", "VAL F1 %", "TEST acc. %", "TEST F1 %"],
                 [[NAMES.get(r["encoder"], r["encoder"]), pct(r["val_accuracy"]), pct(r["val_macro_f1"]), pct(r["test_accuracy"]), pct(r["test_macro_f1"])]
                  for r in rows("representation_linear_probe.csv")])


def _usefulness(keep):
    return table(["Model", "Labels", "Ratio", "Real + generated", "VAL acc. %", "VAL F1 %", "TEST acc. %", "TEST F1 %", "Against ratio 0 (VAL F1)"],
                 [[NAMES.get(r["model"], r["model"]), f"{float(r['label_percent']):.0f} %", f"{float(r['synthetic_ratio']):g}", f"{r['real_images']} + {r['generated_images']}",
                   pm(r, "val_accuracy"), pm(r, "val_macro_f1"), pm(r, "test_accuracy"), pm(r, "test_macro_f1"), r["against_ratio_0"] or "–"]
                  for r in rows("table_2_4_generated_as_training_data.csv") if keep(r)])


def t_usefulness():
    return _usefulness(lambda r: r["model"] == "resnet" and float(r["synthetic_ratio"]) in (0, 1) and float(r["label_percent"]) == 10)


def t_usefulness_extra():
    return _usefulness(lambda r: True)


def t_cost():
    return table(["Model", "Task", "Weights", "Training", "GPU memory", "ms / image", "GPU"],
                 [[NAMES.get(r["model"], r["model"]) if r["task"] == "generation" else r["model"], r["task"], num(r["parameters"]), duration(r["training_time_s"]),
                   (num(r["peak_gpu_mem_mb"]) + " MB") if r["peak_gpu_mem_mb"] else "not recorded", num(r["ms_per_image"], 2), r["gpu"].replace("NVIDIA GeForce ", "")] for r in rows("table_2_6_cost.csv")])


def t_contributions():
    data, body, i = rows("contributions.csv"), [], 0
    for r in data:
        i += r["member"] != "Claude"
        body.append(["AI tool (Claude)" if r["member"] == "Claude" else f"Account {i}", r["commits"], r["active_days"], f"{num(r['code_added'])} / {num(r['code_removed'])}",
                     f"{num(r['notebook_added'])} / {num(r['notebook_removed'])}", f"{num(r['other_added'])} / {num(r['other_removed'])}", r["commits_with_ai_co_author"],
                     r["main_files"].replace("; ", ", ").replace("src/", "")])
    return table(["Git account", "Commits", "Active days", "Code lines + / −", "Notebook lines + / −", "Other lines + / −", "With AI co-author", "Main files"], body)


LONG = {"m1_trials", "vae_grid_other", "step5_seeds"}  # these tables may continue on the next page
CSS = """
@page { size: A4; margin: 18mm 17mm 18mm; @bottom-center { content: counter(page) " / " counter(pages); font: 8pt sans-serif; color: #77756f } }
@page :first { @bottom-center { content: none } }
body { font: 9.7pt/1.48 "DejaVu Serif", Georgia, serif; color: #1a1a19 }
h1, h2, h3, th, figcaption, .cover { font-family: "DejaVu Sans", Arial, sans-serif }
h1 { font-size: 16pt; color: #1f3864; margin: 20pt 0 8pt; break-after: avoid; border-bottom: 1.5pt solid #1f3864; padding-bottom: 4pt }
.cover + h1, h1.new { break-before: page; margin-top: 0 }
h2 { font-size: 12pt; color: #1f3864; margin: 15pt 0 5pt; break-after: avoid } h3 { font-size: 10pt; margin: 11pt 0 3pt; break-after: avoid }
p { margin: 0 0 7pt } ul, ol { margin: 0 0 7pt; padding-left: 16pt } li { margin-bottom: 2.5pt }
table { border-collapse: collapse; width: 100%; font-size: 7.6pt; line-height: 1.32; margin: 5pt 0 10pt; font-family: "DejaVu Sans", Arial, sans-serif; break-inside: avoid }
table.long { break-inside: auto } tr { break-inside: avoid }
th { text-align: left; background: #e9eef6; border-bottom: 1pt solid #1f3864; padding: 3.5pt 4pt; vertical-align: bottom } td { border-bottom: .4pt solid #d5d4ce; padding: 3pt 4pt; vertical-align: top; overflow-wrap: break-word }
tr.best td { background: #fdf3ec; font-weight: bold } .tcap { font: bold 8.6pt "DejaVu Sans", sans-serif; margin: 9pt 0 2pt; break-after: avoid }
figure { margin: 8pt auto 11pt; text-align: center; break-inside: avoid } figure img { max-width: 100% } figcaption { font-size: 8pt; color: #44433f; text-align: left; margin-top: 3pt }
code { font: 8.2pt "DejaVu Sans Mono", monospace; background: #f3f2ee; padding: 0 2pt } pre { background: #f3f2ee; padding: 6pt; font-size: 7.8pt; line-height: 1.35; white-space: pre-wrap }
.cover { text-align: center; padding-top: 26mm } .cover .t { font-size: 25pt; font-weight: bold; color: #1f3864; line-height: 1.25 } .cover .s { font-size: 13pt; margin: 9pt 0 26pt; color: #44433f } .cover p { font-size: 10pt }
blockquote { break-inside: avoid; border-left: 3pt solid #c4511b; margin: 6pt 0 9pt; padding: 3pt 9pt; background: #fdf6f1 } blockquote p { margin: 0 }
.toc ul { list-style: none; padding-left: 0; margin: 0 } .toc ul ul { padding-left: 14pt; font-size: 8.8pt } .toc li { margin: 2.6pt 0 } .toc a { color: #1a1a19; text-decoration: none }
.toc a::after { content: leader(".") target-counter(attr(href), page) } table.team td { height: 34pt; border: .6pt solid #9aa3b5 } table.team th { border: .6pt solid #9aa3b5 } table.team th:nth-child(1) { width: 17% } table.team th:nth-child(2) { width: 20% }
.cover table.team { text-align: left; margin-top: 16pt; font-size: 9pt }
.eq { text-align: center; font-style: italic; margin: 6pt 0 8pt }
"""


def light(path: Path, folder: Path) -> Path:
    """Photo grids are embedded as JPEG, so that the PDF stays small; diagrams and curves stay PNG."""
    if path.stat().st_size < 500_000:
        return path
    out = folder / f"{path.stem}.jpg"
    Image.open(path).convert("RGB").save(out, quality=90, subsampling=0)
    return out


def main() -> None:
    temporary = tempfile.TemporaryDirectory()
    source = (ROOT / "report/milestone2_report.md").read_text(encoding="utf-8")
    counter = {"figure": 0}

    def figure(match):
        name, width, caption = (part.strip() for part in match.group(1).split("|", 2))
        counter["figure"] += 1
        return f'\n<figure><img src="{light(FIGURES / name, Path(temporary.name)).as_uri()}" style="width:{width}"><figcaption><b>Figure {counter["figure"]}.</b> {caption}</figcaption></figure>\n'

    source = re.sub(r"\{\{figure (.+?)\}\}", figure, source, flags=re.S)
    source = re.sub(r"\{\{table (\w+)\}\}", lambda m: "\n" + globals()[f"t_{m.group(1)}"]().replace("<table>", "<table class=long>" if m.group(1) in LONG else "<table>") + "\n", source)
    body = markdown.markdown(source, extensions=["extra", "sane_lists", "toc"], extension_configs={"toc": {"toc_depth": "1-2"}})
    document = f"<html lang=en><head><meta charset=utf-8><title>CSE473 Milestone 2 report</title><style>{CSS}</style></head><body>{body}</body></html>"
    out = ROOT / "report/milestone2_report.pdf"
    HTML(string=document, base_url=str(ROOT)).write_pdf(out)
    print(out, f"{out.stat().st_size / 1e6:.1f} MB, {counter['figure']} figures")


if __name__ == "__main__":
    main()
