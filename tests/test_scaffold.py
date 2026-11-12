"""Smoke checks for the repository scaffold; no models or data are required."""

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_starter_configs_parse_and_have_required_sections():
    expected_sections = {
        "dataset.yaml": {"class_count", "classes", "preprocessing", "splits"},
        "vae.yaml": {"model", "objective", "training"},
        "classification.yaml": {"num_classes", "training", "label_efficiency"},
        "generation.yaml": {"quality_metrics", "synthetic_training"},
    }

    for filename, required_keys in expected_sections.items():
        with (ROOT / "configs" / filename).open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        assert required_keys <= config.keys()


def test_dataset_config_keeps_assignment_classes_pending():
    with (ROOT / "configs" / "dataset.yaml").open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    assert config["assignment_card_status"] == "pending"
    assert len(config["classes"]) == 10
    assert all(item["name"] == "PENDING" for item in config["classes"])
    assert all(item["wordnet_id"] == "PENDING" for item in config["classes"])


def test_required_project_directories_exist():
    required = (
        "src/data",
        "src/models",
        "src/training",
        "src/evaluation",
        "src/visualization",
        "tests",
        "notebooks",
        "results/runs",
        "results/tables",
        "results/figures",
        "report",
    )
    assert all((ROOT / path).is_dir() for path in required)
