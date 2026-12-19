# CMake Cross-Compilation Toolchain for Raspberry Pi OS (64-bit, ARMv8-A NEON)
# Usage:
#   cmake -B build-rpi -G Ninja \
#     -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-rpi-aarch64.cmake \
#     -DKAIRN_LITE_ONLY=ON
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

set(CMAKE_C_COMPILER aarch64-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++)

# Optimize for binary size & ARMv8-A Cortex-A72/A76 NEON (Raspberry Pi 4 / Pi 5)
set(CMAKE_CXX_FLAGS_INIT "-Os -march=armv8-a+crc+simd -flto -ffunction-sections -fdata-sections")
set(CMAKE_EXE_LINKER_FLAGS_INIT "-Wl,--gc-sections -s")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-Wl,--gc-sections -s")

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
