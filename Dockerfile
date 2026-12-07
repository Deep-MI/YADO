# Self-built YADO image. It holds only the environment (in /opt/venv); the repo is mounted at run time.
#   docker build -t yado .
#   docker run --rm --gpus all -u "$(id -u):$(id -g)" -v "$PWD:$PWD" -w "$PWD" yado python wrapper.py ...
#   apptainer build yado.sif dockerfile:.     (Apptainer >= 1.5, needs BuildKit or a Docker daemon)
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9.30 /uv /uvx /usr/local/bin/

# The environment lives outside the repo, because the repo is mounted over the working directory.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PATH=/opt/venv/bin:$PATH

WORKDIR /opt/yado
COPY pyproject.toml uv.lock .python-version ./
# lowmem: xformers, which saves GPU memory for large inputs (docs/xformers.md)
RUN uv sync --frozen --no-cache --extra lowmem --extra registration

# Startup hook of every python in the venv: sets USERNAME=UNKNOWN for a uid without passwd entry
# (docker run -u), where getpass.getuser() fails otherwise (see docker/yado_startup.py). Compiled
# here, because the -u user cannot write bytecode into the venv.
RUN --mount=type=bind,source=docker,target=/install \
    site_packages="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" && \
    install -m 0644 /install/yado_startup.py /install/yado_startup.pth /install/yado_startup.start \
        "$site_packages/" && \
    python -m compileall -q "$site_packages/yado_startup.py"

WORKDIR /workspace
CMD ["bash"]
