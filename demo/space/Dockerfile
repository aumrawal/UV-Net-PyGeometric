# Docker Space for the UV-Net STEP upload demo. Built by Hugging Face from the Space root,
# where demo/space/push_space.py puts this file.
FROM mambaorg/micromamba:1.5.10

COPY --chown=$MAMBA_USER:$MAMBA_USER demo/space/environment.yml /tmp/environment.yml
RUN micromamba install -y -n base -f /tmp/environment.yml && micromamba clean --all --yes
# Put the conda env (python, pip, git) on PATH for the steps below and at run time
ENV PATH=/opt/conda/bin:$PATH
# occwl is not on PyPI or conda-forge
RUN /opt/conda/bin/pip install --no-cache-dir --no-deps git+https://github.com/AutodeskAILab/occwl.git

WORKDIR /app
COPY --chown=$MAMBA_USER:$MAMBA_USER . /app

ENV UVNET_CHECKPOINT=/app/checkpoint/best.pt \
    HOME=/tmp \
    GRADIO_ANALYTICS_ENABLED=False \
    MPLCONFIGDIR=/tmp/matplotlib
EXPOSE 7860
CMD ["/opt/conda/bin/python", "demo/app.py", "--host", "0.0.0.0", "--port", "7860"]
