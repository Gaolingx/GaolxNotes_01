# Windows下PyTorch Gloo不可用排查

## 🧑‍💻 User

pytorch Gloo isn't available on this Windows host?

---
## 😀 默认助手 (7)

I'll check the current PyTorch docs on backend/platform support before answering, since Windows+Gloo support has changed across versions.

## Short answer

Two separate facts worth untangling, because one of them is normal and one isn't:

- **NCCL never exists on Windows.** If your code does the usual "try `nccl`, fall back to `gloo`" dance, Windows will always skip past `nccl`.
- **Gloo *should* be there.** Official Windows wheels (`pip install torch` from `download.pytorch.org` / PyPI, CPU or CUDA) are built with Gloo, and `torch.distributed.is_gloo_available()` returns `True`. So a "Gloo isn't available" error on a stock Windows install is a symptom of *something off in the environment*, not a platform limitation.

One caveat on my side: I couldn't verify against the live docs in this session (the doc host 403'd/timed out and the search engines returned bot challenges), so the above is from knowledge rather than a fresh citation. Also — PyTorch has never worded this error the way you quoted it (`Distributed package doesn't have Gloo support` / `ValueError: Gloo backend is not available` are the shapes I recall). **An error phrased exactly like "Gloo isn't available on this Windows host" smells like a wrapper library** — `accelerate`, Lightning, `deepspeed`, `torchrun`/elastic, or your own guard — reformatting the underlying condition.

If you paste the actual traceback plus which tool printed it, I can be much more precise.

---

## Step 1 — Get the ground truth on the host

Run this and share the output:

```python
import sys, platform, os, torch
import torch.distributed as dist

print(sys.version)
print(platform.platform(), "|", platform.machine())   # watch for ARM64
print("torch:", torch.__version__, "->", torch.__file__)
print("dist available:", dist.is_available())
print("gloo:", dist.is_gloo_available())
print("nccl:", dist.is_nccl_available())
print("mpi :", dist.is_mpi_available())
print("ucc :", getattr(dist, "is_ucc_available", lambda: "n/a")())
print(torch.__config__.parallel_info())
```

Then, if `gloo: True`, confirm it actually *works* (this catches DLL/store problems that the boolean check misses):

```python
import os, tempfile, torch.distributed as dist
p = os.path.join(tempfile.gettempdir(), "store_test").replace("\\", "/")
dist.init_process_group("gloo", init_method=f"file:///{p}", rank=0, world_size=1)
print("ok:", dist.get_rank(), dist.get_world_size())
dist.destroy_process_group()
```

> Note the three slashes: on Windows the init method must be `file:///C:/Users/.../store_test`, not `file://C:/...`. A malformed drive-letter URL is a classic Windows-only failure that gets misreported as "gloo unavailable."

## Step 2 — Map the output to the cause

| What you see | Likely cause | Fix |
|---|---|---|
| `torch.__file__` points to an odd path; version has `+cpu`/`+cuXXX`/`+rocm` oddity | Wrong wheel or a repackaged build (`torch-directml`, self-built, unofficial ARM64 wheel) | Uninstall and reinstall from the official index |
| `dist.is_available()` is `False` | Built with `USE_DISTRIBUTED=0` (source build / unusual channel, e.g. some conda-forge variants) | Use official wheels, or rebuild with `USE_DISTRIBUTED=1` |
| `dist.is_available()` `True`, `is_gloo_available()` `False` | `USE_GLOO=0` build, or gloo DLL failing to load (AV quarantine, missing VC++ redist, mismatched `torch`/`torch` deps) | Reinstall clean; install [VC++ 2015–2022 x64 redist](https://aka.ms/vs/17/release/vc_redist.x64.exe); check `torch\lib\` |
| Both `True`, but `init_process_group` fails | Bad `init_method`, port in use, or elastic/`torchrun` limitation on Windows | Use `file:///` or `tcp://127.0.0.1:PORT`; use `torch.multiprocessing` directly instead of `torchrun` |
| `platform.machine()` is `ARM64` | Official PyTorch has no Windows-ARM64 wheels; you're on an unofficial build | Activate x64 emulation (x64 Python) or use WSL2 |

Clean reinstall (do this in a *fresh* venv — leftover `torch` dirs are a frequent culprit):

```bat
pip uninstall -y torch torchvision torchaudio
pip cache purge
pip install torch --index-url https://download.pytorch.org/whl/cpu
python -c "import torch.distributed as d; print(d.is_gloo_available())"
```

Also check nothing is shadowing the package (`torch.py`/`torch/` in the CWD) and that `pip list | findstr /i torch` shows a single, sane entry.

## Step 3 — If Gloo truly is missing and you just need to move

<details>
<summary>Workarounds, roughly in order of effort</summary>

1. **Single process, no `torch.distributed`.** For one GPU or CPU, `DataParallel` (or plain `torch.compile` / autocast) needs no backend at all. Most Windows "distributed" needs are actually single-node, and Gloo's benefit there is mostly gradient bucketing.
2. **`torch.multiprocessing` + shared file/mmap** for crude data sharding, if you only need process-per-device without collectives.
3. **WSL2 (Ubuntu).** Best real fix: full `nccl` + `gloo`, normal `torchrun`, no wheel roulette. Cost is GPU passthrough setup and I/O across the filesystem boundary (keep data inside WSL's filesystem, not `/mnt/c`).
4. **Linux box / cloud GPU** if you need multi-node.
5. **MPI build** — technically possible on Windows, practically painful; I'd skip it.

</details>

---

To narrow this down fast, the three things that would settle it: the exact traceback text, the library that raised it, and the output of the Step 1 script.
