#@title SelectPFN · GPU · essais isolés et reprise
gpu_type = "G4" #@param {type:"string"}
gpu_mode = "idle" #@param {type:"string"}
gpu_minutes = 0 #@param {type:"integer"}
gpu_step = 48067 #@param {type:"integer"}
gpu_rate = 0.0 #@param {type:"number"}
gpu_allowance = 0.0 #@param {type:"number"}
if gpu_mode != "idle":
    if gpu_type not in ("G4", "L4", "T4"):
        raise ValueError("Choisir le GPU attribué dans Ressources")
    import hashlib, zipfile, runpy
    from pathlib import Path
    from google.colab import files as gpu_files
    gpu_zip = Path("/content/SelectPFN-GPU-48067.zip")
    gpu_sha = "79c79b2c73674b219aa5c05da86d58e706a044a2124c3d2fea4c57cd1c3e673e"
    with gpu_zip.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != gpu_sha:
            raise ValueError("Empreinte du kit GPU incorrecte")
    gpu_dir = gpu_zip.parent / ("gpu-" + gpu_sha[:14])
    gpu_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(gpu_zip) as pack:
        for name in pack.namelist():
            item = gpu_dir / name
            if not item.resolve().is_relative_to(gpu_dir.resolve()) or item.is_symlink():
                raise ValueError(name)
            item.parent.mkdir(exist_ok=True, parents=True)
            if not item.exists():
                item.write_bytes(pack.read(name))
            if item.read_bytes() != pack.read(name):
                raise ValueError(name)
    runpy.run_path(str(gpu_dir/"a100_session.py"))["execute"](
        gpu_dir, gpu_mode, gpu_minutes, gpu_step, gpu_files.download, gpu_rate, gpu_allowance, gpu_type)
else:
    print("GPU désactivé. Aucune étape lancée.")
