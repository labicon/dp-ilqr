#### Headless CPU demo image for DP-iLQR (Distributed Potential iLQR, ICRA 2023).
####
#### Python 3.10 with the pinned upstream requirements.txt (numpy 1.24.1, scipy 1.10.0,
#### matplotlib 3.6.3, sympy 1.11.1, Cython 0.29.33); the C++ dynamics extension
#### (dpilqr/bbdynamics.cpp via Cython) is compiled in place as described in the README.
####
#### Build (from the repository root):
####   docker build -t osrr/labicon__dp-ilqr:demo .
####
#### Run the default demo (unit tests, then centralized Potential-iLQR vs. distributed
#### DP-iLQR in receding horizon on fixed-seed multi-agent scenarios; prints
#### "[demo] RESULT: PASS|FAIL" and exits 0|1):
####   docker run --rm --cpus=3 osrr/labicon__dp-ilqr:demo
#### Options (environment variables, see docker/run_demo.py):
####   -e DEMO_SEED=0  -e DEMO_AGENTS=3,5  -e DEMO_TRIALS=1  -e DEMO_OUT=/path (plots + CSV)
####   -e DEMO_MODELS=DoubleIntDynamics4D,UnicycleDynamics4D,QuadcopterDynamics6D
####   -e DEMO_FIGURE1=0|1  -e DEMO_TESTS=0|1 (upstream unit tests, informational only)
#### Save results.csv and per-run trajectory plots on the host (runs as your uid):
####   mkdir -p out && docker run --rm --cpus=3 --user "$(id -u):$(id -g)" \
####     -v "$PWD/out:/out" -e DEMO_OUT=/out osrr/labicon__dp-ilqr:demo
#### Interactive shell:
####   docker run --rm -it osrr/labicon__dp-ilqr:demo bash
FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MAKEFLAGS=-j3

RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends g++ && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /opt/dp-ilqr
COPY requirements.txt ./
RUN pip install -r requirements.txt pytest==7.2.1 setuptools==65.5.1

COPY . .
RUN pip install --no-build-isolation -e . && \
    python setup.py build_ext --inplace && \
    rm -rf build && \
    python -c "import dpilqr; print(dpilqr.util.repopath)"

RUN useradd --create-home --uid 1000 dpilqr && \
    chown -R dpilqr:dpilqr /opt/dp-ilqr
USER dpilqr

CMD ["python", "docker/run_demo.py"]
