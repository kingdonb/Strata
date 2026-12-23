# Implementation Tasks: Cascade-3 CUDA: measure and remove prefill host sync stalls

Scope (2026-12-23, from the user): Part 1 only. The Part-2 items below stay blocked until the
KV-ladder OOM ticket `spt_01mahrfc5phcmmd304wqadpwxv` has merged.

- [x] Confirm the hold is lifted (user steered 2026-12-23: Part 1 proceeds; Part 2 held on the KV-ladder ticket)
- [x] Environment recon: GPU free (19.4 GiB free, one 85 MiB foreign process left alone), Docker present (CUDA image pulling), HF reachable, 165 GB disk, venv cmake/ninja ready
- [x] Re-run the static sync-site audit on the PR base commit (`grep -n "cudaStreamSynchronize\|cudaEventSynchronize\|cudaDeviceSynchronize" engine/src/cascade3/gpu/c3_gpu_engine.cu`) and confirm the 20-site table from design.md still matches — done; two corrections from the measured runs (design.md "Part 1 measured outcome")
- [x] Check `nvidia-smi` is free before every run (wait-5-min-up-to-6-times policy); obtain the Q4G32 pack into `.scratch/` (download `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata`, or build the labeled synthetic real-shaped pack as fallback); record size and checksum — downloaded, 20,948,321,024 bytes, sha256 `7078e81d…d6b09`
- [x] Write the measurement harness under `.scratch/`: 4,608-token LCG prompt file, serve stdin driver (`GEN 1 seed=77 <ids>`), PP-line parser, 3 fresh-process runs — `.scratch/syncprof/` (driver nvidia-smi-gates every run, 30-min watchdog, READY-to-final-PP window)
- [x] Write the env-gated sync profiler patch locally (`STRATA_C3_SYNC_PROF=1`, per-site ids + blocked-ns, stderr log); keep it uncommitted for now — 20 sites wrapped, default off
- [x] Build `strata-cascade3` with `-DSTRATA_CASCADE3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89` in the CUDA 13.0.2 Docker image; stage binary + CUDA libs under `.scratch/cudalibs/`; smoke-run a short prompt — smoke passed (64-token prompt, 839 ms, all sites firing as expected)
- [x] Part 1: run 3 cold prefills of the 4,608-token prompt (`STRATA_CPU_EXPERTS=0 STRATA_CPU_PREFILL_MAX_TOKENS=0 STRATA_C3_SYNC_PROF=1`); collect per-site counts, blocked ms per site, total prefill ms per run; write results to `.scratch/syncprof-results.md` — 5 runs total (3 required + 2 with GPU-utilization sampling); results in `Strata/.scratch/syncprof/results.md`
- [x] Gate decision from the three runs: raw blocked ratio 93.7-94.2% is far above 3%, but the GPU measures 98-99% SM-busy during the window, so the removable not-needed-for-correctness fraction is ~1-2% — under the gate. Recommendation: close with the numbers, no code change; final call at review (the raw-ratio reading would open Part 2, which stays blocked on the KV-ladder ticket regardless)
Part 2 resolved (2026-12-23, reviewer): the gate reads on the removable fraction (~1-2%; the GPU
measures 98-99% busy during the window) — close with the numbers, no engine change, no Part 2.
Deliverable: one docs-only PR with a `docs/CASCADE3.md` section. The profiler patch stays out of
the tree (saved at `Strata/.scratch/syncprof/sync_prof.patch`); `c3_gpu_engine.cu` untouched.

- [ ] Branch: create `feature/001116-cascade-3-cuda-measure`, merge `origin/main` (name the commit in the PR)
- [ ] docs/CASCADE3.md: the "Host syncs in prefill" section (under 80 lines): the firing sites' table (count, ms each, share), the five runs' prefill/blocked ms, the 98-99% utilization reading + how it was sampled, the no-target conclusion for upstream 421e3dc85 (argmax piggyback already present; between-chunk syncs are 2 tiny saves), the command + machine, the Not run list (RTX 5060 Ti), the keep-the-GPU-fed future-ticket line with no number promised
- [ ] Validate: the docs check(s) + `python3 tools/check_no_ggml.py --sources` = 0 problems
- [ ] Push the branch and propose the PR ([Docs] title; body lists what was run and what was not, with counts)
