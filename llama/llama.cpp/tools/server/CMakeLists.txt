include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

# server-context containing the core server logic, used by llama-server and CLI

set(TARGET server-context)

add_library(${TARGET} STATIC
    server-chat.cpp
    server-chat.h
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-common.cpp
    server-common.h
    server-decision.cpp
    server-decision.h
    server-context.cpp
    server-context.h
    server-realtime.cpp
    server-realtime.h
    server-stream.cpp
    server-stream.h
    server-tools.cpp
    server-tools.h
    server-mcp.cpp
    server-mcp.h
    server-storage.cpp
    server-storage.h
    server-schema.cpp
    server-schema.h
    server-slot-sched.cpp
    server-slot-sched.h
    server-loop-guard.cpp
    server-loop-guard.h
    server-laya.cpp
    server-laya.h
)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

target_include_directories(${TARGET} PRIVATE ../mtmd)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(${TARGET} PUBLIC llama-common mtmd ${CMAKE_THREAD_LIBS_INIT})
target_link_libraries(${TARGET} PRIVATE vendor::hash)

# Clef joint head (zerollama L6) — sources live at repo llama/clef/, not in ggml-org tree.
# Pass -DZEROLLAMA_CLEF_DIR=/path/to/llama/clef from build_llama_server.sh.
if (DEFINED ZEROLLAMA_CLEF_DIR AND EXISTS "${ZEROLLAMA_CLEF_DIR}/clef.cpp")
    target_sources(${TARGET} PRIVATE ${ZEROLLAMA_CLEF_DIR}/clef.cpp)
    target_include_directories(${TARGET} PRIVATE ${ZEROLLAMA_CLEF_DIR})
    message(STATUS "server-context: linking Clef head from ${ZEROLLAMA_CLEF_DIR}")
endif()

# Pass -DZEROLLAMA_STRANDS_DIR=/path/to/llama/strands from build_llama_server.sh.
if (DEFINED ZEROLLAMA_STRANDS_DIR AND EXISTS "${ZEROLLAMA_STRANDS_DIR}/strands.cpp")
    target_sources(${TARGET} PRIVATE ${ZEROLLAMA_STRANDS_DIR}/strands.cpp)
    target_include_directories(${TARGET} PRIVATE ${ZEROLLAMA_STRANDS_DIR})
    message(STATUS "server-context: linking Strands head from ${ZEROLLAMA_STRANDS_DIR}")
endif()


# llama-server-impl: server logic, reusable by app

set(TARGET llama-server-impl)

add_library(${TARGET}
    server.cpp
    server-connect.cpp
    server-connect.h
    server-http.cpp
    server-http.h
    server-models.cpp
    server-models.h
    server-models-sched.cpp
    server-models-sched.h
    server-service.cpp
    server-service.h
)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ../mtmd ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(${TARGET} PUBLIC server-context llama-ui cpp-httplib ${CMAKE_THREAD_LIBS_INIT})

add_dependencies(${TARGET} llama-ui-assets)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# llama-server executable

set(TARGET llama-server)

add_executable(${TARGET} main.cpp)
install(TARGETS ${TARGET} RUNTIME)

target_link_libraries(${TARGET} PRIVATE llama-server-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

# Kokoro TTS — link kokoro_lib when enabled (owns /v1/audio/speech with --kokoro-model).
if (LLAMA_BUILD_KOKORO)
    target_include_directories(${TARGET} PRIVATE ../kokoro/include)
    target_link_libraries(${TARGET} PRIVATE kokoro_lib)
    target_compile_definitions(${TARGET} PRIVATE LLAMA_BUILD_KOKORO)
endif()
