"""Pin the vLLM sources the shared primary CPU tier builds on: SOM_SHARED_PRIMARY=1.

shared_pool.py and shared_pool_spec.py subclass and call into vLLM's CPU
offloading manager, spec, shared region, endpoint, policy base and CUDA host
registration. Nothing in vLLM is edited; if any of those files differs from the one
this was reviewed against, the plugin's assumptions (private attribute names, hook order,
how a region row maps to a chunk id) are void, so main() and the spec refuse to run.
See SHARED_POOL.md.
"""

import os
import re
from hashlib import sha256
from pathlib import Path

EXPECTED = {
    "v1/kv_offload/cpu/manager.py": "6722d26200dbcad0a2501dc0df90308785fa2d1c665dc27fd3cc54bada654dd1",
    "v1/kv_offload/cpu/spec.py": "09ea61f99f5e6a944be2848e62880eeb8e921867bc9b3d7928c337f45bd5c64e",
    "v1/kv_offload/cpu/shared_offload_region.py": "c86ceb4dbe48c7955c50ca14c6cbf41439d6d0bbb0f420e1d8ef9490faaaf4bd",
    "v1/kv_offload/cpu/endpoints/local.py": "d5cf5fad34d40dd0a208705aa3fcab00a6a595467ba2b96830c83b88739fddd8",
    "v1/kv_offload/cpu/policies/base.py": "293e2f97766d0a244622b45dcfff3ff75c5b269d52cb40cf7c42cbc5b9c17521",
    "v1/kv_offload/cpu/retention.py": "b6e11dbf7194ee5f00b81f5c8dbd27049ac783b420ecfc5edc78c63feb023815",
    "v1/kv_offload/cpu/platforms/cuda.py": "71ebc649b56f64325df0fb834eeba4074b95df0c359a513f5d0bacbb047fe435",
    "v1/kv_offload/cpu/worker.py": "9d88435c0e5dc2dc192f59a5698e06ca0897228ea9c081332d65c4246b71429b",
}
SHARED_GIB = re.compile(r"(64|96|128|160|192|256)")


def verify(root: Path) -> None:
    """Refuse a vLLM tree whose pinned files differ."""
    for name, digest in EXPECTED.items():
        if sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError("unrecognized pinned source " + name)


def environment_ok(env: dict[str, str]) -> bool:
    """The shared primary replaces the per-rank host tier; nothing else may claim one."""
    # Fork change: earlier runtime patches also required a specific Slurm job name; dropped.
    return (
        env.get("SOM_SHARED_PRIMARY") == "1"
        and env.get("SOM_SHARED_HOST") == "1"
        and SHARED_GIB.fullmatch(env.get("SOM_SHARED_HOST_GIB", "")) is not None
        and env.get("SOM_HOST_GIB", "0") == "0"
        and env.get("SOM_DISK_GIB", "0") == "0"
        and env.get("SOM_HOST_MIN_TOKENS", "0") == "0"
        and env.get("SOM_LAZY", "0") == "0"
        and env.get("SOM_EP", "0") == "0"
        and env.get("SOM_TP", "1") == "1"
    )


def main() -> None:
    # Fork change: earlier runtime patches also checked for a job-private venv; dropped.
    import vllm

    if not environment_ok(dict(os.environ)):
        raise SystemExit("requires the shared primary tier environment")
    verify(Path(vllm.__file__).resolve().parent)
    print("verified pinned vLLM sources for the shared primary tier")


if __name__ == "__main__":
    main()
