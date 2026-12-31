date: 2026-12-23
question: Which allocation of the stash snapshot memory is quicker on first write: vector, huge-page hint, plain fresh pages, parallel first touch (#1644)?
setup: RX 9060 XT (`gfx1200`), Ryzen 9 9950X, 60.5 GiB RAM, Fedora 44, desktop in use; HIP server stash time of a 16K-token conversation (Inkling int4 with DSpark, six values per arm) and a microbenchmark of 1.6 GB (median of five); a rented 122-thread machine for the same microbenchmark
result: stash time of 16K tokens: vector 122 ms, huge-page hint 828 ms, plain fresh pages 123 ms; microbenchmark at 8 threads on the PC: vector 0.346 s, plain mmap 0.082 s; on the quiet rented machine plain mmap 0.405 s at 8 threads and 0.331 s at 16, slower again at 61; huge-page hint dropped, parallel first touch kept
file: research/measurements/2026-12-23-stash-fresh-pages.md
