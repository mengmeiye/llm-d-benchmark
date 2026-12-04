"""What ``llmdbenchmark run`` and the model download leave in a namespace carries
``app.kubernetes.io/managed-by: llm-d-benchmark``, so another tool sharing the
namespace can tell those objects apart."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from llmdbenchmark.executor.command import CommandResult
from llmdbenchmark.parser.render_plans import RenderPlans
from llmdbenchmark.standup.steps.step_04_model_namespace import ModelNamespaceStep
from llmdbenchmark.utilities.kube_helpers import with_managed_by

_ROOT = Path(__file__).resolve().parents[1]
_SCENARIO = _ROOT / "config" / "scenarios" / "guides" / "optimized-baseline.yaml"
_LABEL = {"app.kubernetes.io/managed-by": "llm-d-benchmark"}
_HOSTPATH = {"storage": {"hostPath": {"enabled": True, "path": "/mnt/models"}}}


class _Logger:
    def __getattr__(self, _name: str) -> Any:
        return lambda *_args, **_kwargs: None


def _render(tmp_path: Path, overrides: dict) -> Path:
    result = RenderPlans(
        template_dir=_ROOT / "config" / "templates" / "jinja",
        defaults_file=_ROOT / "config" / "templates" / "values" / "defaults.yaml",
        scenarios_file=_SCENARIO,
        output_dir=tmp_path / "plan",
        logger=_Logger(),
        setup_overrides=overrides,
    ).eval()
    assert not result.has_errors
    return tmp_path / "plan" / "optimized-baseline"


def _labels(path: Path, kind: str) -> dict[str, str]:
    documents = [
        doc for doc in yaml.safe_load_all(path.read_text(encoding="utf-8")) if doc
    ]
    (document,) = [doc for doc in documents if doc["kind"] == kind]
    return document["metadata"].get("labels") or {}


def test_with_managed_by_keeps_labels_and_data() -> None:
    manifest = (
        "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: scripts\n  labels:\n    app: x\n"
        "data:\n  run.sh: |\n    #!/bin/sh\n    echo ok\n"
    )
    document = yaml.safe_load(with_managed_by(manifest))
    assert document["metadata"]["labels"] == {"app": "x", **_LABEL}
    assert document["data"] == {"run.sh": "#!/bin/sh\necho ok\n"}


@pytest.mark.parametrize("manifest", ["", "   \n", "- a\n- b\n"])
def test_with_managed_by_leaves_anything_but_one_object(manifest: str) -> None:
    assert with_managed_by(manifest) == manifest


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("01_pvc_workload-pvc.yaml", "PersistentVolumeClaim"),
        ("02_pvc_model-pvc.yaml", "PersistentVolumeClaim"),
        ("04_download_job.yaml", "Job"),
        ("06_pod_access_to_harness_data.yaml", "Pod"),
        ("07_service_access_to_harness_data.yaml", "Service"),
    ],
)
def test_rendered_run_objects_are_labelled(
    tmp_path: Path, name: str, kind: str
) -> None:
    labels = _labels(_render(tmp_path, {}) / name, kind)
    assert labels.items() >= _LABEL.items()


def test_hostpath_download_daemonset_is_labelled(tmp_path: Path) -> None:
    labels = _labels(
        _render(tmp_path, _HOSTPATH) / "03_download_daemonset.yaml", "DaemonSet"
    )
    assert labels.items() >= _LABEL.items()


def test_context_secret_is_labelled(tmp_path: Path) -> None:
    kubeconfig = tmp_path / "kubeconfig"
    kubeconfig.write_text("apiVersion: v1\nkind: Config\n", encoding="utf-8")
    applied: list[dict] = []

    class _Cmd:
        def kube(self, *args: str, **_kwargs: Any) -> CommandResult:
            if args[0] == "apply":  # the manifest file is removed right after
                applied.append(
                    yaml.safe_load(Path(args[2]).read_text(encoding="utf-8"))
                )
                return CommandResult(command="apply", exit_code=0)
            stdout = "apiVersion: v1\nkind: Secret\nmetadata:\n  name: llmdbench-context\ndata:\n  llmdbench-context: YQ==\n"
            return CommandResult(command="create", exit_code=0, stdout=stdout)

    class _Context:
        logger = _Logger()

        def __init__(self) -> None:
            self.kubeconfig = str(kubeconfig)

        def require_namespace(self) -> str:
            return "bench"

    errors: list[str] = []
    ModelNamespaceStep()._add_context_secret(
        _Cmd(),
        _Context(),
        errors,
        {"control": {"contextSecretName": "llmdbench-context"}},
    )
    assert errors == []
    assert applied[0]["metadata"]["labels"] == _LABEL
    assert applied[0]["data"] == {"llmdbench-context": "YQ=="}
