# The evaluation server clones this repository at the submitted commit and builds
# this file itself, so everything the submission needs must be in the repository:
# its runtime has no network access. The Dockerfile lives at the repository root
# because that is where `docker build .` looks and where the baseline repository
# keeps it.
#
# The package versions must match the ones that pickled the bundle, or scikit-learn
# will refuse to unpickle it.
FROM python:3.11-slim

WORKDIR /submission

COPY submission/requirements.txt /submission/requirements.txt
RUN pip install --no-cache-dir -r /submission/requirements.txt

# CPU wheels only. The control-route ResNet18 is the single torch model here and it
# runs four 250px crops per field; a CUDA build would be several GB and would risk a
# driver mismatch on a server that promises no GPU. Versions match the build the
# weights were trained with.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.11.0 torchvision==0.26.0

# the inference path is the same code the leave-one-source-out numbers were measured
# with, not a reimplementation of it
COPY src/features.py src/loso.py src/router.py src/stack.py \
     src/train_baseline.py src/normalize.py src/plate_prior.py \
     src/infer.py src/cnn_predict.py src/model_cnn.py /submission/
COPY submission/submission.py /submission/

# The bundle is 188 MB and git hosts reject files over 100 MB, so it is committed as
# chunks (src/split_bundle.py) and reassembled here. The checksum is verified during
# the build: a partial clone or an unfetched Git LFS pointer would otherwise produce
# an image that builds cleanly and fails at load time.
COPY models/final_bundle.joblib.part* models/final_bundle.joblib.manifest.json \
     /submission/models/
RUN cd /submission/models \
 && cat final_bundle.joblib.part* > final_bundle.joblib \
 && python -c "import hashlib,json,sys; m=json.load(open('final_bundle.joblib.manifest.json')); h=hashlib.sha256(open('final_bundle.joblib','rb').read()).hexdigest(); sys.exit(0 if h==m['sha256'] else f\"bundle checksum {h} != {m['sha256']}\")" \
 && rm final_bundle.joblib.part* \
 && ls -l final_bundle.joblib

ENV PYTHONPATH=/submission
