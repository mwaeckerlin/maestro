# Ubuntu and not the Alpine very-base: PyTorch and the CUDA wheels exist for
# glibc only, so the build stage is mwaeckerlin/ubuntu-very-base and the final
# stage mwaeckerlin/ubuntu-scratch, the Ubuntu counterparts of very-base and
# scratch.

#### static: the two programs of the image that are linked statically ####
FROM mwaeckerlin/ubuntu-very-base AS static
RUN apt-get update && $PKG_INSTALL build-essential
# the program that starts a program of a user under his Landlock rule set
# (per-user homes): setpriv of util-linux takes no rule set Maestro built and
# knows no access right after truncate; linked statically, so no library path
# of the program's environment reaches it
COPY bin/landlock-exec.c /opt/maestro/bin/landlock-exec.c
RUN gcc -O2 -Wall -Wextra -Werror -static -o /usr/local/bin/maestro-landlock-exec /opt/maestro/bin/landlock-exec.c
# the HEALTHCHECK: linked statically, so a check under memory pressure loads no
# interpreter and no library
COPY bin/maestro-health.c /opt/maestro/bin/maestro-health.c
RUN gcc -O2 -Wall -Wextra -Werror -static -o /usr/local/bin/maestro-health /opt/maestro/bin/maestro-health.c

#### build: the upstream source and its Python environment ####
FROM mwaeckerlin/ubuntu-very-base AS build
RUN apt-get update && $PKG_INSTALL ca-certificates curl git python3 build-essential nodejs npm ffmpeg libgl1 libglib2.0-0 libportaudio2
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
ENV UV_PYTHON_INSTALL_DIR="/opt/maestro/python" \
    UV_CACHE_DIR="/root/.cache/uv" \
    npm_config_cache="/root/.npm" \
    UV_LINK_MODE="copy" \
    UV_COMPILE_BYTECODE="1" \
    VIRTUAL_ENV="/opt/maestro/venv" \
    # A slow or interrupted package feed must make the build slow, never make it
    # fail: upstream pulls onnxruntime-gpu from a nightly feed that timed out
    # after 30s, and on a flaky link the large CUDA wheels broke off and failed
    # after the default three retries.
    UV_HTTP_TIMEOUT="600" \
    UV_HTTP_RETRIES="10" \
    UV_CONCURRENT_DOWNLOADS="2"
COPY bin/upstream-install.py bin/collect-runtime.py /opt/maestro/bin/
# The upstream source, main branch by default; BuildKit compares the remote
# commit on every build, so a new upstream commit rebuilds from here.
ARG MAESTRO_SOURCE="https://github.com/Blizaine/Maestro.git#main"
ADD ${MAESTRO_SOURCE} /opt/maestro/src
WORKDIR /opt/maestro/src
# The Python version of upstream's CUDA 13 runtime, read from its launcher.
RUN uv venv --managed-python --python "$(python3 /opt/maestro/bin/upstream-install.py python-version)" "${VIRTUAL_ENV}"

#### install: the steps of upstream's install.js, without Pinokio ####
# The cache ids are those of the earlier ubuntu-base build, so the packages
# already downloaded there are used again.
FROM build AS install
RUN --mount=type=cache,id=/home/somebody/.cache/uv,target=/root/.cache/uv \
    python3 /opt/maestro/bin/upstream-install.py requirements
RUN --mount=type=cache,id=/home/somebody/.cache/uv,target=/root/.cache/uv \
    python3 /opt/maestro/bin/upstream-install.py onnxruntime-gpu
RUN --mount=type=cache,id=/home/somebody/.cache/uv,target=/root/.cache/uv \
    uv pip install hf-xet pip
RUN --mount=type=cache,id=/home/somebody/.cache/uv,target=/root/.cache/uv \
    python3 /opt/maestro/bin/upstream-install.py torch
RUN --mount=type=cache,id=/home/somebody/.cache/uv,target=/root/.cache/uv \
    python3 /opt/maestro/bin/upstream-install.py aarch64-extras
# Both helpers of upstream install optional kernels and report a missing wheel
# instead of failing, the way they do under Pinokio; where every Linux wheel a
# helper names is for another architecture, it is skipped.
RUN --mount=type=cache,id=/home/somebody/.cache/uv,target=/root/.cache/uv \
    python3 /opt/maestro/bin/upstream-install.py optional-kernels scripts/install_optional_cuda_acceleration.py
RUN --mount=type=cache,id=/home/somebody/.cache/uv,target=/root/.cache/uv \
    python3 /opt/maestro/bin/upstream-install.py optional-kernels scripts/install_gguf_kernels.py
# the score packages YuE2 would install into the venv, which Maestro cannot write at run time
RUN --mount=type=cache,id=/home/somebody/.cache/uv,target=/root/.cache/uv \
    python3 /opt/maestro/bin/upstream-install.py yue2-score
RUN python3 /opt/maestro/bin/upstream-install.py seedvc
# Maestro runs the component, it never updates it through git
RUN rm -rf app/postprocessing/seedvc/.git
RUN python3 /opt/maestro/bin/upstream-install.py foreign-libraries
# DejaVu Sans, the font the editor's export names for its titles on Linux
RUN apt-get update && $PKG_INSTALL fonts-dejavu-core
WORKDIR /opt/maestro/src/ui
RUN --mount=type=cache,id=/home/somebody/.npm,target=/root/.npm npm ci
# The song writer settings of the Write Song panel and of the prompt enhancement
WORKDIR /opt/maestro/src
COPY patch/ui/songWriter.ts ui/src/lib/songWriter.ts
COPY patch/ui/SongWriterSettings.tsx ui/src/components/Sidebar/SongWriterSettings.tsx
COPY bin/upstream-patch.py /opt/maestro/bin/upstream-patch.py
RUN python3 /opt/maestro/bin/upstream-patch.py ui
WORKDIR /opt/maestro/src/ui
# the type check of upstream's `npm run build`
RUN npx tsc -b
# Relative asset URLs, so the interface also works below a path prefix. Vite
# builds directly: the build script of upstream's `npm run build` takes no
# --base, and its receipt is for upstream's own checks.
RUN npx vite build --base=./
COPY app/maestro-base-path.js dist/maestro-base-path.js
RUN sed -i 's#<head>#<head><script src="./maestro-base-path.js"></script>#' dist/index.html
RUN grep -q 'src="./maestro-base-path.js"' dist/index.html
RUN rm -rf node_modules
WORKDIR /opt/maestro/src
COPY app/maestro_serve.py app/maestro_serve.py
# the language model calls of the API in worker threads, the song writer, the
# prompt enhancement, the gate between generations and a change of the model,
# the pre-download of models without checkpoint URLs, and the per-user homes
# with their video decoder, which reads a video in a process of its own, the
# read timeout of the language model, the values of the GPU, and the start of
# the Studio jobs recovered after a restart
COPY app/maestro_off_loop.py app/maestro_song_writer.py app/maestro_enhancer.py app/maestro_model_gate.py app/maestro_model_files.py app/maestro_users.py app/maestro_routes.py app/maestro_video_decoder.py app/maestro_llm_timeout.py app/maestro_gpu_stats.py app/maestro_resume.py app/
RUN python3 /opt/maestro/bin/upstream-patch.py launch
# the Studio jobs Maestro recovers after a restart start with the server
RUN python3 /opt/maestro/bin/upstream-patch.py resume
# every request of the language model waits as long as services.llm_timeout_seconds says
RUN python3 /opt/maestro/bin/upstream-patch.py llm
# a value of the GPU that NVML refuses, such as the memory of the GB10, loses only that value
RUN python3 /opt/maestro/bin/upstream-patch.py gpu
RUN "${VIRTUAL_ENV}/bin/python" -m compileall -q app
COPY --from=static /usr/local/bin/maestro-landlock-exec /usr/local/bin/maestro-health /usr/local/bin/

# The runtime closure for the final stage: the shared libraries of every
# binary in /opt/maestro, ffmpeg for the media pipeline with the fonts of the
# editor's titles, the Landlock starter of the per-user homes, git for plugin
# installation, and gcc with the C library headers, because Triton compiles
# its CUDA launchers with the C compiler when a model runs for the first time.
RUN python3 /opt/maestro/bin/collect-runtime.py /runtime \
      --scan /opt/maestro \
      --files /usr/bin/ffmpeg /usr/bin/ffprobe /usr/share/fonts/truetype/dejavu /usr/local/bin/maestro-landlock-exec /usr/local/bin/maestro-health \
              /usr/bin/git /usr/lib/git-core /usr/share/git-core \
              /usr/bin/gcc /usr/bin/cc \
              /etc/ssl/certs /usr/share/ca-certificates \
              /etc/ld.so.conf /etc/ld.so.conf.d /sbin \
      --packages 'gcc-[0-9]*' 'cpp-[0-9]*' 'libgcc-[0-9]*-dev' 'binutils*' \
                 libc6-dev linux-libc-dev libcrypt-dev libportaudio2
# Triton and ctypes run `/sbin/ldconfig -p` to find libcuda. Where Ubuntu ships
# /sbin/ldconfig as a shell script around ldconfig.real, the binary takes its
# name, because the final image has no shell to run the script.
RUN if [ -e /usr/sbin/ldconfig.real ]; then LDCONFIG=/usr/sbin/ldconfig.real; else LDCONFIG=/usr/sbin/ldconfig; fi \
    && install -D -m 755 "${LDCONFIG}" /runtime/usr/sbin/ldconfig \
    && "${LDCONFIG}" -r /runtime
RUN install -d -m 1777 /runtime/tmp
# Maestro binds its Agent Access settings to /etc/machine-id; the launcher
# writes the id of the installation into the state directory on its first
# start, so every new container of the installation reads the same id.
RUN ln -s /state/machine-id /runtime/etc/machine-id
RUN install -d /volumes/models /volumes/output /volumes/state
# the home of the user Maestro runs as, outside /home, where the per-user homes
# are mounted (MAESTRO_HOMES=/home)
RUN install -d -m 0700 /maestro-home
# the temporary folder of the compilers of Triton and torch and of the shared
# servers, outside every folder a program of a user reads or changes
RUN install -d -m 0700 /maestro-tmp

#### the final image: no shell, no package manager ####
FROM mwaeckerlin/ubuntu-scratch
# HOME: the caches Maestro and its libraries keep in the home, such as
# ~/.triton/autotune of its Triton kernels, ~/.cache and ~/.config, lie outside
# /home, where the per-user homes are mounted. The caches of Triton and
# Inductor hold compiled code Maestro's own process loads for every user, so
# they lie there as well: a program of a user reads /opt and writes none of it.
ENV CONTAINERNAME="maestro" \
    HOME="/opt/maestro/home" \
    RUN_HOME="/opt/maestro/home" \
    PATH="/opt/maestro/venv/bin:/usr/local/bin:/usr/bin" \
    VIRTUAL_ENV="/opt/maestro/venv" \
    MAESTRO_CONFIG="" \
    HF_HOME="/models/huggingface" \
    TRITON_CACHE_DIR="/opt/maestro/home/.triton/cache" \
    TORCHINDUCTOR_CACHE_DIR="/opt/maestro/home/.cache/torchinductor" \
    GIT_PYTHON_GIT_EXECUTABLE="/usr/bin/git" \
    PYTHONUNBUFFERED="1" \
    PYTHONUTF8="1" \
    HF_HUB_DISABLE_TELEMETRY="1" \
    GRADIO_ANALYTICS_ENABLED="False" \
    DO_NOT_TRACK="1" \
    NVIDIA_VISIBLE_DEVICES="all" \
    NVIDIA_DRIVER_CAPABILITIES="compute,utility,video"
EXPOSE 42003
VOLUME ["/models", "/output", "/state"]
# The engine import takes minutes on a first start; the server listens only
# once everything is up.
HEALTHCHECK --interval=30s --timeout=15s --start-period=900s --retries=3 \
    CMD ["/usr/local/bin/maestro-health"]
WORKDIR /state
ENTRYPOINT ["/opt/maestro/venv/bin/python", "/opt/maestro/src/app/maestro_serve.py"]
COPY --from=install /runtime/ /
COPY --from=install --chown=0:0 /opt/maestro/python /opt/maestro/python
COPY --from=install --chown=0:0 /opt/maestro/venv /opt/maestro/venv
COPY --from=install --chown=0:0 /opt/maestro/src /opt/maestro/src
COPY --from=install --chown=${RUN_USER}:${RUN_GROUP} /volumes/ /
COPY --from=install --chown=${RUN_USER}:${RUN_GROUP} /maestro-home /opt/maestro/home
COPY --from=install --chown=${RUN_USER}:${RUN_GROUP} /maestro-tmp /maestro-tmp
