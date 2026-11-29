"""Assignment deployment contracts that syntax-only YAML checks cannot verify."""

import json
from pathlib import Path

import yaml


def test_kubernetes_service_routes_to_four_healthy_api_pods():
    deployment = yaml.safe_load(Path("k8s/deployment.yaml").read_text(encoding="utf-8-sig"))
    service = yaml.safe_load(Path("k8s/service.yaml").read_text(encoding="utf-8-sig"))
    assert deployment["metadata"]["name"] == "mp096-api"
    assert service["metadata"]["name"] == "mp096-svc"
    assert deployment["spec"]["replicas"] == 4
    labels = deployment["spec"]["template"]["metadata"]["labels"]
    assert deployment["spec"]["selector"]["matchLabels"] == labels
    assert service["spec"]["selector"] == labels
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    assert container["image"] == "mp096-api:1.0"
    assert container["ports"][0]["containerPort"] == 8000
    service_port = service["spec"]["ports"][0]
    assert service_port["port"] == 80
    assert service_port["targetPort"] == 8000
    assert service_port.get("protocol", "TCP") == "TCP"
    for probe in ("readinessProbe", "livenessProbe"):
        assert container[probe]["httpGet"] == {"path": "/health", "port": 8000}
    assert (
        container["livenessProbe"]["initialDelaySeconds"]
        > container["readinessProbe"]["initialDelaySeconds"]
    )


def test_container_packages_the_champion_and_required_entry_point():
    lines = Path("Dockerfile").read_text().splitlines()
    assert lines[0] == "FROM python:3.12-slim"
    dependency_copy = lines.index("COPY requirements.txt ./")
    install = next(i for i, line in enumerate(lines) if "pip install -r requirements.txt" in line)
    assert dependency_copy < install < lines.index("COPY src/ ./src/")
    assert "COPY app/ ./app/" in lines
    assert "COPY models/model.joblib ./models/model.joblib" in lines
    assert "EXPOSE 8000" in lines
    command = json.loads(next(line[4:] for line in lines if line.startswith("CMD ")))
    assert command == ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
    ignored = set(Path(".dockerignore").read_text().splitlines())
    assert {".git", ".venv*", "data", "mlruns", "mlartifacts", ".env"} <= ignored
    assert "models" not in ignored
