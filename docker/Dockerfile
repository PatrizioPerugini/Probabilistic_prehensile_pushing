# Probabilistic prehensile pushing (RA-L 2025): headless replication image.
# Build (from the repository root):
#   docker build -f docker/Dockerfile -t prehensile-pushing-demo .
# Run the demo (a few minutes, CPU only), then the test of the motion cones (a few seconds):
#   docker run --init --rm --cpus=2 --memory=6g prehensile-pushing-demo
#   docker run --init --rm prehensile-pushing-demo python /opt/demo/cone_test.py [--src /opt/ppp_fix]
# /opt/ppp      the authors' code as shipped
# /opt/ppp_fix  a copy with two fixes of ours: optimizer.py:113 cos -> sin; main_nlp.py:102-122 dedented
# gurobipy is a stand-in that raises when used: only MotionConeG needs it, and nothing calls that class.
FROM python:3.10.13-slim-bookworm
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY main.py LICENSE /opt/ppp/
COPY utils /opt/ppp/utils
COPY MC_OPTIMIZATION /opt/ppp/MC_OPTIMIZATION
COPY in_hand_manipulation /opt/ppp/in_hand_manipulation
COPY docker/demo /opt/demo
RUN cp /opt/demo/gurobipy_standin.py "$(python -c 'import site; print(site.getsitepackages()[0])')/gurobipy.py" \
 && cp -r /opt/ppp /opt/ppp_fix \
 && sed -i '113s/math.cos/math.sin/' /opt/ppp_fix/MC_OPTIMIZATION/optimizer.py \
 && sed -i '102,122s/^    //' /opt/ppp_fix/MC_OPTIMIZATION/main_nlp.py \
 && python -m compileall -q /opt/ppp /opt/ppp_fix /opt/demo \
 && useradd -m -u 1000 demo && mkdir /work && cd /work \
 && PYTHONPATH=/opt/ppp python -c "from utils.fast_mc import MotionCone; MotionCone().get_functions()" \
 && chown -R demo /work && chmod -R a+rwX /work
WORKDIR /work
USER demo
CMD ["python", "/opt/demo/run_demo.py"]
