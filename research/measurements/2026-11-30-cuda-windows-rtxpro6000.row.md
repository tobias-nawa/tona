date: 2026-11-30
question: Does the CUDA backend built natively on Windows (MSVC 19.52 + nvcc 13.5, #128) pass its tests and serve both APIs on a real GPU, and what does a Windows user meet in the installer, CLI and app? (RTX PRO 6000 Blackwell, `sm_120`; functional run, one pass each, no speed claim)
setup: configure, build, `ctest -L unit`, `ctest -R cuda`, mini Coder model with MTP head on `tona-server --backend cuda`, OpenAI and Anthropic request, `tona setup/doctor/status/start/stop/update/uninstall`, `tona-app` build, `go test`, HTTP checks, one screenshot
result: build 276 s, unit 89/89, device tests 5/5 on the named GPU, both APIs HTTP 200 (mini model, 114 to 247 ms per 48-token request); user flow: 14 findings (setup finds no CUDA backend, wrong class, Linux wording, `tona start` not found in a build folder, 4 of 11 Go test packages fail on Windows)
file: research/measurements/2026-11-30-cuda-windows-rtxpro6000.md
