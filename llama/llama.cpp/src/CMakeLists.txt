llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-memory-kv-ext.cpp
    llama-dflash-stubs.cpp
    llama-mmap.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-shortlist.cpp
    llama-vocab.cpp
    llama-vocab-regex.cpp
    unicode-data.cpp
    unicode.cpp
    ollama-compat/llama-ollama-compat.cpp
    ollama-compat/llama-ollama-compat-util.cpp
)

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(llama PRIVATE ollama-compat)
target_include_directories(llama PUBLIC ../include)
# vec_dot and the Q4_K/Q6_K/Q8_0 block layouts live next to the CPU backend.
target_include_directories(llama PRIVATE ../ggml/src ../ggml/src/ggml-cpu)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)
target_link_libraries(llama PRIVATE ggml-cpu)

# zerollama M22: optional UMA broker client for Darwin Metal admission (libuma_client only).
if (ZEROLLAMA_UMA)
    if (NOT ZEROLLAMA_UMA_INCLUDE OR NOT ZEROLLAMA_UMA_LIB)
        message(FATAL_ERROR "ZEROLLAMA_UMA=ON requires -DZEROLLAMA_UMA_INCLUDE=... and -DZEROLLAMA_UMA_LIB=...")
    endif()
    target_compile_definitions(llama PRIVATE ZEROLLAMA_UMA=1)
    target_include_directories(llama PRIVATE "${ZEROLLAMA_UMA_INCLUDE}")
    target_link_libraries(llama PRIVATE "${ZEROLLAMA_UMA_LIB}")
    message(STATUS "ZEROLLAMA_UMA: linking ${ZEROLLAMA_UMA_LIB}")
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
target_compile_definitions(llama PRIVATE LLAMA_KV_EXT_WRITABLE_PAGE_MAP=1)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()
# zerollama Phase 15 v47: external buffer alias probe + validate (no tensor mutation)
target_compile_definitions(llama PRIVATE LLAMA_KV_EXT_EXTERNAL_ALIAS=1)
# zerollama Phase 15 v48: CPU-only donor-buffer overlay bind (opt-in, zero-copy KV cache alloc)
target_compile_definitions(llama PRIVATE LLAMA_KV_EXT_DONOR_BUFFER=1)
