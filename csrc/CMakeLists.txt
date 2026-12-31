# Compile llama.cpp (copie épinglée) en bibliothèques STATIQUES + la coquille oell_shim.
# Appelé par build.rs ; ne pas lancer à la main (voir build.rs pour les variables utiles).
cmake_minimum_required(VERSION 3.14)
project(oell_shim LANGUAGES C CXX)

if(NOT LLAMA_CPP_DIR)
  message(FATAL_ERROR "LLAMA_CPP_DIR doit pointer vers la copie épinglée de llama.cpp")
endif()
if(NOT DEFINED OELL_GGML_NATIVE)
  set(OELL_GGML_NATIVE OFF)
endif()
if(NOT DEFINED OELL_GGML_OPENMP)
  set(OELL_GGML_OPENMP OFF)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Ces archives finissent dans un .so (cdylib) : code indépendant de la position obligatoire.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
foreach(opt LLAMA_BUILD_COMMON LLAMA_BUILD_TESTS LLAMA_BUILD_TOOLS LLAMA_BUILD_EXAMPLES
            LLAMA_BUILD_SERVER LLAMA_BUILD_APP)
  set(${opt} OFF CACHE BOOL "" FORCE)
endforeach()
# Vision : libmtmd seule. Sans sous-processus : pas de repli ffmpeg (donc pas de WebP ni de vidéo),
# indisponible sous Android de toute façon.
set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
set(LLAMA_SUBPROCESS OFF CACHE BOOL "" FORCE)
set(GGML_CCACHE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP ${OELL_GGML_OPENMP} CACHE BOOL "" FORCE)
set(GGML_NATIVE ${OELL_GGML_NATIVE} CACHE BOOL "" FORCE)
if(ANDROID AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  if(NOT DEFINED OELL_ARM_ARCH)
    set(OELL_ARM_ARCH "armv8.2-a+dotprod+fp16")
  endif()
  if(OELL_ARM_ARCH)
    add_compile_options("-march=${OELL_ARM_ARCH}")
  endif()
endif()

add_subdirectory("${LLAMA_CPP_DIR}" llama EXCLUDE_FROM_ALL)

add_library(oell_shim STATIC oell_shim.cpp oell_shim.h)
target_link_libraries(oell_shim PUBLIC llama mtmd)
target_include_directories(oell_shim PRIVATE "${LLAMA_CPP_DIR}/tools/mtmd")
