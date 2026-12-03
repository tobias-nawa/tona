date: 2026-11-18
question: What does the 9950X read from and write to RAM, and from how many threads (the 58 / 31 GB/s of the doc are the 9600X's single CCD) (#164)?
setup: `bench/micro/rambench` 2 GiB buffers, 7 repetitions x 2 runs per pin mode (compact, spread), threads 1 to 32, one exclusive job
result: **read** 72 GB/s with both CCDs (2 to 8 spread threads; 16 compact threads 68; 32 threads 73 to 74), one CCD alone 55 to 57; **write** (stream) 57 GB/s with both CCDs, 31 on one; copy 63 to 67; below the predicted 75 to 90 read (71 to 77 % of the 96 GB/s theoretical); runs agree within 0.5 GB/s
file: research/measurements/2026-11-17-ram-bandwidth-9950x.md
