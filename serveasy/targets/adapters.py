"""The built-in targets: local, docker, modal, replicate, bentoml, ray, sagemaker."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from serveasy.targets.base import AUTOMATED, EXPORT, GUIDED, DeploymentAdapter, DeploymentResult, register
from serveasy.targets.package import Package


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _runtime_requirements(package: Package) -> str:
    """requirements minus serveasy itself (installed separately so its source can be chosen)."""
    return "\n".join(r for r in package.requirements if not r.startswith("serveasy")) + "\n"


def _tag(package: Package) -> str:
    return f"serveasy-{package.name}:{package.version}".lower()


# ---- local ------------------------------------------------------------------------------------------------

class LocalAdapter(DeploymentAdapter):
    name = "local"
    level = AUTOMATED
    description = "Run the package on this machine with `serveasy serve`."
    strengths = ("tabular", "text", "cpu_ok", "development")
    port = 8000

    def prepare(self, package, out_dir):
        return []

    def commands(self, package, out_dir):
        return [[sys.executable, "-m", "serveasy.cli", "serve", "--models-dir", str(Path(out_dir) / "models"),
                 "--port", str(self.port)]]

    def url(self, package):
        return f"http://localhost:{self.port}"

    def deploy(self, package, out_dir, *, dry_run=True, runner=None):
        cmds = self.commands(package, out_dir)
        steps = [" ".join(c) for c in cmds]
        if dry_run:
            return DeploymentResult(True, self.name, steps=steps, url=self.url(package),
                                    message="local: dry run. Nothing was started.")
        proc = (runner or subprocess.Popen)(cmds[0], cwd=str(out_dir))
        pid = getattr(proc, "pid", None)
        if pid:
            _write(Path(out_dir) / ".serveasy.pid", str(pid))
        return DeploymentResult(True, self.name, executed=True, steps=steps, url=self.url(package),
                                message=f"local: serving on {self.url(package)} (pid {pid}).")


# ---- docker -----------------------------------------------------------------------------------------------

class DockerAdapter(DeploymentAdapter):
    name = "docker"
    level = AUTOMATED
    description = "A Dockerfile and compose file; `deploy` builds the image and starts a container."
    tools = ("docker",)
    strengths = ("anything", "portable", "cpu_ok", "gpu_optional")

    def prepare(self, package, out_dir):
        out = Path(out_dir)
        files = [
            _write(out / "Dockerfile", f"""\
# Built by `serveasy export --target docker`. Not run until you run it.
FROM python:3.12-slim
WORKDIR /app
# Where serveasy comes from: PyPI by default; point at a wheel with --build-arg SERVEASY_SPEC=/path/to.whl
ARG SERVEASY_SPEC=serveasy
COPY requirements.docker.txt .
RUN pip install --no-cache-dir "${{SERVEASY_SPEC}}" && pip install --no-cache-dir -r requirements.docker.txt
COPY models models
ENV MODELS_DIR=/app/models
EXPOSE 8000
CMD ["serveasy", "serve", "--host", "0.0.0.0", "--models-dir", "models", "--port", "8000"]
"""),
            _write(out / "requirements.docker.txt", _runtime_requirements(package)),
            _write(out / ".dockerignore", "__pycache__\n*.pyc\n.serveasy.pid\n*.zip\n"),
            _write(out / "docker-compose.yml", f"""\
services:
  {package.name}:
    build: .
    image: {_tag(package)}
    ports:
      - "8000:8000"
    environment:
      MODELS_DIR: /app/models
    restart: unless-stopped
"""),
        ]
        return files

    def commands(self, package, out_dir):
        tag = _tag(package)
        return [["docker", "build", "-t", tag, "."],
                ["docker", "run", "-d", "--name", f"serveasy-{package.name}", "-p", "8000:8000", tag]]

    def url(self, package):
        return "http://localhost:8000"


# ---- modal ------------------------------------------------------------------------------------------------

class ModalAdapter(DeploymentAdapter):
    name = "modal"
    level = AUTOMATED
    description = "A Modal app serving the package as a web endpoint; `deploy` runs `modal deploy`."
    tools = ("modal",)
    strengths = ("gpu", "bursty", "large_model", "serverless")

    def prepare(self, package, out_dir):
        gpu = "gpu=\"T4\", " if (package.manifest.get("device") == "gpu") else ""
        return [
            _write(Path(out_dir) / "requirements.docker.txt", _runtime_requirements(package)),
            _write(Path(out_dir) / "modal_app.py", f'''\
"""Modal app for {package.name}:{package.version}. Written by `serveasy export --target modal`.

    modal deploy modal_app.py
"""
import modal

app = modal.App({package.name!r})

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("serveasy")
    .pip_install_from_requirements("requirements.docker.txt")
    .env({{"MODELS_DIR": "/root/models"}})
    .add_local_dir("models", "/root/models")
)


@app.function(image=image, {gpu}timeout=300)
@modal.asgi_app()
def web():
    from serveasy.adapters.http.app import app as serveasy_app
    return serveasy_app
'''),
        ]

    def commands(self, package, out_dir):
        return [["modal", "deploy", "modal_app.py"]]


# ---- replicate ----------------------------------------------------------------------------------------------

class ReplicateAdapter(DeploymentAdapter):
    name = "replicate"
    level = GUIDED
    description = "A Cog project (cog.yaml + predict.py) for Replicate. You run `cog push`."
    tools = ("cog",)
    strengths = ("vision", "generative", "gpu", "public_demo")

    def prepare(self, package, out_dir):
        out = Path(out_dir)
        gpu = "true" if package.manifest.get("device") == "gpu" else "false"
        reqs = "\n".join(f'    - "{r}"' for r in package.requirements if not r.startswith("serveasy"))
        return [
            _write(out / "cog.yaml", f"""\
build:
  gpu: {gpu}
  python_version: "3.12"
  python_packages:
    - "serveasy"
{reqs}
predict: "predict.py:Predictor"
"""),
            _write(out / "predict.py", f'''\
"""Cog predictor for {package.name}:{package.version}. Written by `serveasy export --target replicate`."""
import json

from cog import BasePredictor, Input


class Predictor(BasePredictor):
    def setup(self):
        from serveasy.domain.registry.registry import ModelRegistry
        self.pipeline = ModelRegistry(models_dir="models").get({package.name!r}, {package.version!r})

    def predict(self, data: str = Input(description="JSON-encoded input for the model")) -> str:
        return json.dumps(self.pipeline.run(json.loads(data)), default=str)
'''),
        ]

    def commands(self, package, out_dir):
        return [["cog", "login"], ["cog", "push", f"r8.im/<your-username>/{package.name}"]]

    def guide(self, package, out_dir):
        return [
            "Create the model on https://replicate.com/create (it must exist before the first push).",
            "cog login",
            f"cog push r8.im/<your-username>/{package.name}",
            "Test it with `cog predict -i data='[1, 2, 3]'` first if you have Docker running.",
        ]


# ---- export-only targets --------------------------------------------------------------------------------------

class BentoAdapter(DeploymentAdapter):
    name = "bentoml"
    level = EXPORT
    description = "A BentoML service and bentofile.yaml."
    strengths = ("batching", "multi_model", "kubernetes")

    def prepare(self, package, out_dir):
        out = Path(out_dir)
        return [
            _write(out / "service.py", f'''\
"""BentoML service for {package.name}:{package.version}. Written by `serveasy export --target bentoml`."""
import bentoml
from typing import Any


@bentoml.service
class {_class_name(package.name)}:
    def __init__(self) -> None:
        from serveasy.domain.registry.registry import ModelRegistry
        self.pipeline = ModelRegistry(models_dir="models").get({package.name!r}, {package.version!r})

    @bentoml.api
    def predict(self, data: Any) -> Any:
        return self.pipeline.run(data)
'''),
            _write(out / "bentofile.yaml", f"""\
service: "service:{_class_name(package.name)}"
include:
  - "service.py"
  - "models/"
python:
  requirements_txt: "./requirements.docker.txt"
"""),
            _write(out / "requirements.docker.txt", _runtime_requirements(package) + "bentoml\nserveasy\n"),
        ]

    def guide(self, package, out_dir):
        return ["pip install bentoml", "bentoml serve service:" + _class_name(package.name),
                "bentoml build   # then: bentoml containerize <name>"]


class RayAdapter(DeploymentAdapter):
    name = "ray"
    level = EXPORT
    description = "A Ray Serve application."
    strengths = ("scale_out", "multi_model", "gpu")

    def prepare(self, package, out_dir):
        out = Path(out_dir)
        return [
            _write(out / "serve_app.py", f'''\
"""Ray Serve app for {package.name}:{package.version}. Written by `serveasy export --target ray`.

    serve run serve_app:app
"""
from ray import serve
from starlette.requests import Request


@serve.deployment
class Model:
    def __init__(self):
        from serveasy.domain.registry.registry import ModelRegistry
        self.pipeline = ModelRegistry(models_dir="models").get({package.name!r}, {package.version!r})

    async def __call__(self, request: Request):
        body = await request.json()
        return {{"result": self.pipeline.run(body["data"])}}


app = Model.bind()
'''),
            _write(out / "requirements.docker.txt", _runtime_requirements(package) + 'ray[serve]\nserveasy\n'),
        ]

    def guide(self, package, out_dir):
        return ["pip install 'ray[serve]' serveasy", "serve run serve_app:app"]


class SageMakerAdapter(DeploymentAdapter):
    name = "sagemaker"
    level = EXPORT
    description = "An inference.py (model_fn/input_fn/predict_fn/output_fn) for a SageMaker endpoint."
    strengths = ("managed", "autoscaling", "aws")

    def prepare(self, package, out_dir):
        out = Path(out_dir)
        return [
            _write(out / "code" / "inference.py", f'''\
"""SageMaker handlers for {package.name}:{package.version}. Written by `serveasy export --target sagemaker`.

Put `models/` and `code/` into model.tar.gz:   tar -czf model.tar.gz models code
"""
import json
import os


def model_fn(model_dir):
    from serveasy.domain.registry.registry import ModelRegistry
    return ModelRegistry(models_dir=os.path.join(model_dir, "models")).get({package.name!r}, {package.version!r})


def input_fn(body, content_type="application/json"):
    if content_type != "application/json":
        raise ValueError("send application/json")
    parsed = json.loads(body)
    return parsed["data"] if isinstance(parsed, dict) and "data" in parsed else parsed


def predict_fn(data, model):
    return model.run(data)


def output_fn(prediction, accept="application/json"):
    return json.dumps({{"result": prediction}}, default=str), "application/json"
'''),
            _write(out / "code" / "requirements.txt", "\n".join(package.requirements) + "\n"),
        ]

    def guide(self, package, out_dir):
        return [
            "tar -czf model.tar.gz models code",
            "aws s3 cp model.tar.gz s3://<your-bucket>/" + package.name + "/model.tar.gz",
            "Create a SageMaker model from that S3 object with a Python inference container, "
            "entry point code/inference.py, then an endpoint config and endpoint.",
        ]


def _class_name(name: str) -> str:
    parts = [p for p in "".join(c if c.isalnum() else " " for c in name).split() if p]
    return "".join(p.capitalize() for p in parts) or "Model"


for _a in (LocalAdapter(), DockerAdapter(), ModalAdapter(), ReplicateAdapter(), BentoAdapter(), RayAdapter(), SageMakerAdapter()):
    register(_a)
