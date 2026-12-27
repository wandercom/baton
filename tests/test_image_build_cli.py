"""Independent checks of the public 'baton image build' contract.

Docker is a recording executable on a private PATH. The observations are the
inputs Baton actually delivers to a Docker process and the catalog Baton saves.
These tests exercise recipe selection without pulling or executing any image.
"""

import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

import pytest


NODE = "orders-api"
TAG = "example.invalid/orders:acceptance"
DIGEST = "sha256:" + "ab" * 32

# A FROM scratch build needs no external image. COPY also gives the choice of
# context a consequence: the payload exists only inside the service directory.
OWNED_RECIPE = b'FROM scratch\nCOPY ["service payload.txt", "/payload.txt"]\n'

LANGUAGES = {
    "typescript": {
        "package.json": '{"name":"orders","private":true}',
        "index.ts": "export {};",
    },
    "python": {"pyproject.toml": '[project]\nname = "orders"\nversion = "1.0"\n'},
    "php": {"composer.json": '{"name":"example/orders"}', "index.php": "<?php echo 1;"},
    "ruby": {"Gemfile": 'gem "rails"\n', "config.ru": "run Rails.application\n"},
    "rust": {
        "Cargo.toml": '[package]\nname = "orders"\nversion = "0.1.0"\n',
        "src/main.rs": "fn main() {}",
    },
    "go": {
        "go.mod": "module example.invalid/orders\n",
        "main.go": "package main\nfunc main() {}",
    },
    # Catch a denylist of the four named unsupported runtimes that still
    # falls back to Python for projects outside that list.
    "unity": {"Assets/Orders.cs": "public class Orders {}"},
}


# Capture effective paths and recipe bytes while temporary build inputs exist.
# The runner accepts any readable recipe, including the wrong language. Only
# assertions on Baton's outputs decide whether a build used the correct one.
DOCKER = r"""
import argparse
import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
digest = os.environ["IMAGE_ID"]
if args[:1] == ["build"]:
    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument("-f", "--file")
    options.add_argument("-t", "--tag", action="append", default=[])
    options.add_argument("context", type=Path)
    build, _ = options.parse_known_args(args[1:])
    context = build.context.resolve()
    recipe = Path(build.file) if build.file else context / "Dockerfile"
    event = {"context": str(context), "file": str(recipe.resolve()), "tags": build.tag}
    if recipe.is_file():
        event["recipe"] = recipe.read_bytes().decode()
    with Path(os.environ["BUILD_LOG"]).open("a") as stream:
        print(json.dumps(event), file=stream)
    if "recipe" not in event:
        sys.exit("Dockerfile is missing")
    if os.environ.get("REJECT_BUILD"):
        sys.exit("local build failed")
    print(f"#1 writing image {digest} done", file=sys.stderr)
    print(f"Successfully built {digest}")
else:
    sys.exit(f"Unexpected local docker command: {args!r}")
"""


def write_files(directory, files):
    for name, content in files.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


class ImageCLI:
    def __init__(self, root):
        self.project = root / "empty project"
        self.service = root / "service source"
        self.log = root / "build.jsonl"
        home = root / "home"
        commands = root / "bin"
        for directory in (self.project, self.service, home, commands):
            directory.mkdir()
        docker = commands / "docker"
        docker.write_text(f"#!{sys.executable}\n" + DOCKER)
        docker.chmod(0o755)
        self.env = {
            "HOME": str(home),
            "PATH": str(commands),
            "BUILD_LOG": str(self.log),
            "IMAGE_ID": DIGEST,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        # Use the package selected by pytest (editable install or source tree)
        # in the isolated child. Do not inherit developer startup/config paths.
        package = importlib.util.find_spec("baton")
        assert package and package.submodule_search_locations, (
            "Baton must be importable in the test environment"
        )
        self.env["PYTHONPATH"] = os.pathsep.join(
            str(Path(location).resolve().parent)
            for location in package.submodule_search_locations
        )

    def run(self, *args):
        return subprocess.run(
            [
                sys.executable,
                "-P",
                "-c",
                "import sys; from baton.cli import main; sys.exit(main(sys.argv[1:]))",
                *args,
            ],
            cwd=self.project.parent,
            env=self.env,
            text=True,
            capture_output=True,
            timeout=30,
        )

    def build(self, tag=None):
        flags = [
            "--node",
            NODE,
            "--dir",
            str(self.project),
            "--path",
            str(self.service),
        ]
        if tag is not None:
            flags.extend(["--tag", tag])
        return self.run("image", "build", *flags)

    def builds(self):
        return (
            [json.loads(line) for line in self.log.read_text().splitlines()]
            if self.log.exists()
            else []
        )

    def node_records(self):
        path = self.project / ".baton" / "images.json"
        records = json.loads(path.read_text()) if path.exists() else []
        assert isinstance(records, list), records
        return [record for record in records if record["node_name"] == NODE]


@pytest.fixture
def cli(tmp_path):
    return ImageCLI(tmp_path)


def assert_success(result):
    assert result.returncode == 0, result.stdout + result.stderr


def only_build(cli):
    builds = cli.builds()
    assert len(builds) == 1, builds
    return builds[0]


def write_service(cli, language):
    write_files(cli.service, LANGUAGES[language])
    if language == "ruby":
        # Legacy project layout from the Validator's contract. Model an
        # upgrade without depending on today's generator retaining its files.
        write_files(
            cli.project,
            {
                f".baton/dockerfiles/Dockerfile.{NODE}": "FROM node:22\nCOPY . /old-app\n"
            },
        )


@pytest.mark.parametrize(
    "language", ["typescript", "python", "php", "ruby", "rust", "go"]
)
def test_build_delivers_service_dockerfile_and_context(cli, language):
    """A successful exit with a generated recipe or project-root context is wrong."""
    write_service(cli, language)
    (cli.service / "service payload.txt").write_text(language)
    dockerfile = cli.service / "Dockerfile"
    dockerfile.write_bytes(OWNED_RECIPE)

    assert_success(cli.build(TAG))

    build = only_build(cli)
    assert Path(build["context"]) == cli.service.resolve()
    assert Path(build["file"]) == dockerfile.resolve()
    assert build["recipe"].encode() == OWNED_RECIPE
    assert TAG in build["tags"]


@pytest.mark.parametrize("language", ["php", "ruby", "rust", "go", "unity"])
def test_unsupported_service_requires_a_dockerfile_before_build(cli, language):
    """Even a Docker runner willing to build Python must receive no build here."""
    write_service(cli, language)
    result = cli.build(TAG)

    assert cli.builds() == [], "Baton handed an unsupported service to Docker"
    assert result.returncode != 0
    diagnostic = result.stderr + result.stdout
    assert "dockerfile" in diagnostic.lower(), diagnostic
    assert cli.node_records() == []


def launch_command(recipe):
    """Read the final stage's ENTRYPOINT and CMD at the Docker process boundary."""
    commands = {}
    for instruction, value in re.findall(
        r"^[ \t]*(FROM|ENTRYPOINT|CMD)[ \t]+(.+)$", recipe, re.MULTILINE | re.IGNORECASE
    ):
        if instruction.upper() == "FROM":
            commands.clear()
        else:
            value = value.strip()
            commands[instruction.upper()] = (
                json.loads(value) if value.startswith("[") else shlex.split(value)
            )
    command = commands.get("ENTRYPOINT", []) + commands.get("CMD", [])
    assert command, recipe
    return command


PYTHON_APP = {"app.py": "print('orders ready')\n"}
PYTHON_MAIN = {"main.py": "print('orders ready')\n"}
PYTHON_MODULE = {
    "app/__main__.py": "from .handler import ready\nprint(ready)\n",
    "app/handler.py": "ready = 'orders ready'\n",
}


@pytest.mark.parametrize(
    ("files", "runtime"),
    [
        pytest.param(
            {
                "package.json": '{"name":"orders","main":"index.js","scripts":{"start":"node index.js"}}',
                "index.js": "console.log('orders ready');",
            },
            "node",
            id="node-package",
        ),
        pytest.param(
            {**LANGUAGES["python"], **PYTHON_APP},
            "python",
            id="python-project",
        ),
        pytest.param(
            {"requirements.txt": "", **PYTHON_MAIN},
            "python",
            id="python-requirements",
        ),
        pytest.param(PYTHON_APP, "python", id="raw-app"),
        pytest.param(PYTHON_MAIN, "python", id="raw-main"),
        pytest.param(PYTHON_MODULE, "python", id="raw-module"),
    ],
)
def test_generates_a_recipe_for_supported_services(cli, files, runtime):
    """A refusal, a missing recipe, or a recipe for the other runtime loses compatibility."""
    write_files(cli.service, files)
    assert_success(cli.build(TAG))

    build = only_build(cli)
    assert Path(build["context"]) == cli.service.resolve()
    assert TAG in build["tags"]
    executable, *args = launch_command(build["recipe"])
    program = Path(executable).name
    if runtime == "node":
        # Both forms reach index.js according to this fixture's package.json.
        if program == "npm":
            assert args in (["start"], ["run", "start"]), args
        else:
            assert program in {"node", "nodejs"} and len(args) == 1, (program, args)
            assert Path(args[0]) in {Path("index.js"), Path(".")}, args
    else:
        assert re.fullmatch(r"python(?:3(?:\.\d+)?)?", program), executable
        entry = [arg for arg in args if arg not in {"-B", "-u", "-O", "-OO"}]
        if entry[:1] == ["-m"]:
            assert entry[1:] in (["app"], ["main"]), entry
        else:
            assert len(entry) == 1 and Path(entry[0]).as_posix() in files, entry
        # Use the test interpreter for the selected Python launch. An incorrect
        # script, unimportable module or direct launch of the package file fails.
        launched = subprocess.run(
            [sys.executable, "-S", *args],
            cwd=cli.service,
            env={
                "HOME": cli.env["HOME"],
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert_success(launched)
        assert launched.stdout.strip() == "orders ready"


def test_success_is_listed_and_failed_rebuild_preserves_last_result(cli):
    """An untagged request must publish the actual tag; a failed rebuild cannot replace it."""
    write_files(cli.service, {"service payload.txt": NODE})
    (cli.service / "Dockerfile").write_bytes(OWNED_RECIPE)

    assert_success(cli.build())
    build = only_build(cli)
    (saved,) = cli.node_records()
    assert saved["tag"] == "baton-orders-api:latest"
    assert saved["tag"] in build["tags"]
    assert saved["built_at"]
    assert saved["digest"] == DIGEST
    listed = cli.run("image", "list", "--dir", str(cli.project))
    assert_success(listed)
    assert NODE in listed.stdout and saved["tag"] in listed.stdout, listed.stdout

    cli.env["REJECT_BUILD"] = "1"
    failed = cli.build(TAG)
    (rejected,) = cli.builds()[1:]
    assert TAG in rejected["tags"]
    assert failed.returncode != 0
    assert cli.node_records() == [saved]
