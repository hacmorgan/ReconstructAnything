# OpenMVS for ReconstructAnything's second dense engine (Task 32, docs/devtools/spikes/2026-10-openmvs.md).
#
# CPU build (default):
#   docker build -t reconstruct-anything/openmvs:2.4.0-cpu docker/openmvs
# CUDA build for the GTX 980 (sm_52). CUDA 13 dropped Maxwell, so the toolkit must stay on 12.x:
#   docker build -t reconstruct-anything/openmvs:2.4.0-cuda \
#     --build-arg BUILD_IMAGE=nvidia/cuda:12.6.3-devel-ubuntu24.04@sha256:392c0df7b577ecae17a17f6ba7f2009c217bb4422f8431c053ae9af61a8c148a \
#     --build-arg RUN_IMAGE=nvidia/cuda:12.6.3-runtime-ubuntu24.04@sha256:92906d87596d638d35015c6353053121bd299d25943b875763321653884ba924 \
#     --build-arg CUDA=ON --build-arg CUDA_ARCHITECTURES=52 docker/openmvs
#
# Tools run as the calling user with the workspace as working directory and relative paths:
# an absolute input with --working-folder crashed the 2019 build, and a working folder the tool
# cannot write silently loses every depth map.

ARG BUILD_IMAGE=ubuntu:24.04@sha256:24737cef17f4e22b1977df7d9a05e77c4e28b7da5b8911f8d8ccda136bf3573c
ARG RUN_IMAGE=ubuntu:24.04@sha256:24737cef17f4e22b1977df7d9a05e77c4e28b7da5b8911f8d8ccda136bf3573c

FROM ${BUILD_IMAGE} AS build
ARG CUDA=OFF
ARG CUDA_ARCHITECTURES=52
ARG OPENMVS_TAG=v2.4.0
ARG OPENMVS_COMMIT=58117204c86bbb11a0b25b26a8987676cf11274d
ARG VCG_COMMIT=658ba36d0a5666650da6e066b4794efc5a463407
# OpenMVS 2.4 needs CGAL 6 (Ubuntu 24.04 ships 5.6); header-only, so only installed.
ARG CGAL_TAG=v6.0.1
ARG JOBS=16

RUN DEBIAN_FRONTEND=noninteractive apt-get update -yq && \
    DEBIAN_FRONTEND=noninteractive apt-get install -yq --no-install-recommends \
      build-essential ca-certificates cmake git pkg-config \
      libboost-iostreams-dev libboost-program-options-dev libboost-serialization-dev \
      libboost-system-dev libboost-thread-dev libeigen3-dev libgmp-dev \
      libjpeg-dev libjxl-dev libmpfr-dev libnanoflann-dev libopencv-dev libpng-dev \
      libtiff-dev zlib1g-dev && \
    rm -rf /var/lib/apt/lists/*

RUN git clone --quiet --branch ${CGAL_TAG} --depth 1 https://github.com/CGAL/cgal.git /src/cgal && \
    cmake -S /src/cgal -B /src/cgal-build -DCMAKE_BUILD_TYPE=Release && \
    cmake --install /src/cgal-build && rm -rf /src/cgal /src/cgal-build

RUN git clone --quiet https://github.com/cdcseacave/VCG.git /src/vcglib && \
    git -C /src/vcglib checkout --quiet ${VCG_COMMIT} && \
    git clone --quiet --branch ${OPENMVS_TAG} --depth 1 \
      https://github.com/cdcseacave/openMVS.git /src/openMVS && \
    test "$(git -C /src/openMVS rev-parse HEAD)" = "${OPENMVS_COMMIT}" && \
    # Ubuntu 24.04's OpenCV 4.6 predates IMWRITE_JPEGXL_QUALITY (640, OpenCV 4.11); only
    # writing .jxl images uses it, which this project never does.
    sed -i 's/cv::IMWRITE_JPEGXL_QUALITY/640/' /src/openMVS/libs/Common/Types.inl

RUN cmake -S /src/openMVS -B /build -DCMAKE_BUILD_TYPE=Release -DVCG_ROOT=/src/vcglib \
      -DOpenMVS_USE_CUDA=${CUDA} -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES} \
      -DOpenMVS_BUILD_VIEWER=OFF -DOpenMVS_USE_PYTHON=OFF -DOpenMVS_USE_BREAKPAD=OFF \
      -DOpenMVS_ENABLE_TESTS=OFF -DOpenMVS_USE_CERES=OFF \
      -DCMAKE_INSTALL_PREFIX=/opt/openmvs && \
    cmake --build /build -j ${JOBS} && \
    cmake --install /build && \
    echo "${OPENMVS_TAG} ${OPENMVS_COMMIT} cuda=${CUDA} arch=${CUDA_ARCHITECTURES}" \
      > /opt/openmvs/BUILD

FROM ${RUN_IMAGE}
ARG CUDA=OFF
ARG CUDA_ARCHITECTURES=52
ARG OPENMVS_TAG=v2.4.0
ARG OPENMVS_COMMIT=58117204c86bbb11a0b25b26a8987676cf11274d
# What the OpenMVS catalogue records and the runner checks before a run.
LABEL org.reconstruct-anything.openmvs="${OPENMVS_TAG} ${OPENMVS_COMMIT} cuda=${CUDA} arch=${CUDA_ARCHITECTURES}"
RUN DEBIAN_FRONTEND=noninteractive apt-get update -yq && \
    DEBIAN_FRONTEND=noninteractive apt-get install -yq --no-install-recommends \
      libboost-iostreams1.83.0 libboost-program-options1.83.0 libboost-serialization1.83.0 \
      libboost-system1.83.0 libgmp10 libgomp1 libjpeg-turbo8 libjxl0.7 libmpfr6 \
      libopencv-calib3d406t64 libopencv-core406t64 libopencv-imgcodecs406t64 \
      libopencv-imgproc406t64 libpng16-16t64 libtiff6 zlib1g && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/openmvs /opt/openmvs
# Every library resolves, except the CUDA driver library the NVIDIA runtime mounts at run time.
RUN ! (for f in /opt/openmvs/bin/OpenMVS/*; do ldd "$f"; done | grep 'not found' \
      | grep -v 'libcuda\.so')
ENV PATH=/opt/openmvs/bin/OpenMVS:/opt/openmvs/bin:$PATH
WORKDIR /work
