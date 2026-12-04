#!/usr/bin/env python3
"""Convert pipelines to FP8 on a cloud machine and upload only the results.

    python convert_fp8.py <me/repo> <source>:<component> [...]
    python convert_fp8.py me/light-fp8 krea/Krea-2-Turbo:transformer krea/Krea-2-Turbo:text-encoder

Runs `light convert -delete-source` for each item (no GPU; disk for the
result plus one source file), uploads the folder to the Hub repo <me/repo>
and deletes it. The repo is created private, and a public one is refused:
many of these licences restrict sharing the weights. Items already in the
repo are skipped, so an interrupted run can be repeated. Needs `light` on
PATH (or LIGHT=<binary>) and a Hub login that can write (`hf auth login`).

Then, on the machine with the GPU:

    light image -transformer me/light-fp8/<folder> -text-encoder me/light-fp8/<folder> <source> <prompt>
"""
import glob, os, shutil, subprocess, sys, time

from huggingface_hub import HfApi

dest, items = sys.argv[1], [a.rsplit(":", 1) for a in sys.argv[2:]]
if not items or any(len(i) != 2 for i in items):
    sys.exit(__doc__)
light = os.environ.get("LIGHT", "light")
work = os.path.abspath(os.environ.get("WORK", "light-fp8-work"))
api = HfApi()
api.create_repo(dest, private=True, exist_ok=True)
if not api.repo_info(dest).private:
    sys.exit(f"{dest} is public: converted weights go to a private repo")

done = []
for src, comp in items:
    name = f"{src.replace('/', '--')}-{comp}-fp8"
    have = {f.rsplit("/", 1)[0] for f in api.list_repo_files(dest) if f.endswith("/light_convert.json")}
    if name in have:
        print(f"{name}: already in {dest}", flush=True)
        done.append(name)
        continue
    out = os.path.join(work, name)
    t = time.time()
    subprocess.run([light, "convert", "-delete-source", "-component", comp, "-o", out, src], check=True)
    size = sum(os.path.getsize(f) for f in glob.glob(out + "/*"))
    print(f"{name}: {size / 1e9:.1f} GB converted in {time.time() - t:.0f} s, uploading", flush=True)
    t = time.time()
    # One commit: the folder is in the repo completely or not at all.
    api.upload_folder(repo_id=dest, folder_path=out, path_in_repo=name, commit_message=f"{src} {comp}, FP8")
    sizes = {f.rfilename: f.size for f in api.repo_info(dest, files_metadata=True).siblings}
    for f in glob.glob(out + "/*"):
        if sizes.get(f"{name}/{os.path.basename(f)}") != os.path.getsize(f):
            sys.exit(f"{name}/{os.path.basename(f)}: not complete in {dest}; kept {out}")
    print(f"{name}: uploaded in {time.time() - t:.0f} s", flush=True)
    shutil.rmtree(out)
    done.append(name)
print("DONE", *(f"{dest}/{n}" for n in done), sep="\n  ", flush=True)
