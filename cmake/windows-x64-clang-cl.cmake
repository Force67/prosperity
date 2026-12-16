# Toolchain for Windows x64 with clang-cl, on an x64 or an ARM64 host.
#
# Run from a Visual Studio developer prompt for x64 (vcvarsall x64, or
# arm64_amd64 on an ARM64 host) so the x64 MSVC libraries and Windows SDK are
# on LIB and INCLUDE. LLVM's clang-cl and lld-link are used from PATH, or from
# the LLVM install directory when given as -DLLVM_ROOT=...
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR AMD64)

set(_llvm_hints)
if(LLVM_ROOT)
  list(APPEND _llvm_hints "${LLVM_ROOT}/bin")
endif()
list(APPEND _llvm_hints "$ENV{ProgramFiles}/LLVM/bin")

find_program(DELTA_CLANG_CL clang-cl HINTS ${_llvm_hints} REQUIRED)
find_program(DELTA_LLD_LINK lld-link HINTS ${_llvm_hints} REQUIRED)
find_program(DELTA_LLVM_LIB llvm-lib HINTS ${_llvm_hints} REQUIRED)

set(CMAKE_C_COMPILER "${DELTA_CLANG_CL}")
set(CMAKE_CXX_COMPILER "${DELTA_CLANG_CL}")
set(CMAKE_LINKER "${DELTA_LLD_LINK}")
set(CMAKE_AR "${DELTA_LLVM_LIB}")
# The .rc scripts under _res are UTF-16, which llvm-rc's preprocessing cannot
# read; the Windows SDK's rc.exe from the developer prompt can.
find_program(CMAKE_RC_COMPILER rc REQUIRED)
set(CMAKE_C_COMPILER_TARGET x86_64-pc-windows-msvc)
set(CMAKE_CXX_COMPILER_TARGET x86_64-pc-windows-msvc)
