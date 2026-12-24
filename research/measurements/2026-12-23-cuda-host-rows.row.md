date: 2026-12-23
question: CUDA (RTX 5060 Ti 16 GB, PCIe 5.0 x8), Inkling 2 Mini IQ3_S, int8 KV, 4 GiB held: does a staged aligned row read of host experts speed up decode?
setup: `TONA_CUDA_HOST_ROWS=0` against 1, drafter on, 8 prompts of 300 tokens, order A B B A, 83 of 128 experts resident per layer
result: decode (drafter on) 33.95 to 44.70 tok/s, +31.6% [+28.0, +35.2] paired over 8 prompts; bits equal without drafter (int8, int4, host ring on); 3 of 8 drafter replies differ between arms through the draft width (equal with a fixed width 7 and 3), none within an arm; width 1 (no drafter) -14.8% ms per pass [-16.0, -13.6], 24.30 to 20.67; context rule: plan context 116,069 against 65,536 gives 78.96 to 81.89 tok/s, loss -3.79% [-6.58, -1.07] against the 2.9% line
file: research/measurements/2026-12-23-cuda-host-rows.md
