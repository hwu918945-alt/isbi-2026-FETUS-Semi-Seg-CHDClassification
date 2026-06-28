FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime

ARG USER_ID=1000
ARG GROUP_ID=1000

# create a non-root user
RUN groupadd -g ${GROUP_ID} committee && \
    useradd -m -u ${USER_ID} -g committee committee

# workspace
WORKDIR /workspace

# copy the requirements.txt and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy other code
COPY . .

# modify permissions
RUN chown -R committee:committee /workspace
USER committee

# set environment variables
ENV DATA_DIR=/workspace/data \
    OUTPUT_DIR=/workspace/output

# default command
CMD ["python", "inference.py"]
