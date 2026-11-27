# Image Linux x86_64 pour HiGP (paquets publiés uniquement pour Linux x86_64).
# Sur un Mac Intel, Docker l'exécute nativement, sans émulation.
FROM --platform=linux/amd64 python:3.12-slim

# libgomp1 : bibliothèque OpenMP utilisée par le code C++ multithreadé de HiGP
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# PyTorch en version CPU seulement (HiGP n'utilise pas le GPU ; évite ~4 Go de CUDA)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.5.1"

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

WORKDIR /work
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--IdentityProvider.token="]
