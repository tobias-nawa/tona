# The cpu backend: plain C++ on top of the CPU reference, linked into tona-server on every platform
add_library(tona_backend_cpu STATIC cpu_backend.cpp)
target_include_directories(tona_backend_cpu PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(tona_backend_cpu PUBLIC tona_backend tona_cpu)
target_compile_definitions(tona_backend_cpu INTERFACE TONA_HAVE_CPU=1)
