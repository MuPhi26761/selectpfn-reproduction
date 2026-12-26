#@title SelectPFN · GP compact sur A100 · 25 000 et 100 000 étapes
gp_mode = "idle" #@param {type:"string"}
gp_step = 4738 #@param {type:"integer"}
gp_minutes = 0 #@param {type:"integer"}
gp_rate = 9.59 #@param {type:"number"}
gp_allowance = 0.0 #@param {type:"number"}
if gp_mode != "idle":
    import hashlib, zipfile, runpy
    from pathlib import Path
    from google.colab import files as gp_files
    gp_zip = Path("/content/SelectPFN-GP-compact-4738.zip")
    gp_sha = "f6cea8ff9562a636ddc5579b2acf36470b6b2a018c6dcc0d66c592f919206054"
    with gp_zip.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != gp_sha:
            raise ValueError("Empreinte du kit différente")
    gp_root = gp_zip.parent / ("gp-" + gp_sha[:14])
    gp_root.mkdir(exist_ok=True)
    with zipfile.ZipFile(gp_zip) as ark:
        for item in ark.namelist():
            path = gp_root / item
            if path.parent.resolve() != gp_root.resolve() or path.is_symlink():
                raise ValueError(item)
            if not path.exists():
                path.write_bytes(ark.read(item))
            if path.read_bytes() != ark.read(item):
                raise ValueError(item)
    runpy.run_path(str(gp_root / "gp_colab_bridge.py"))["execute"](
        gp_root, gp_mode, gp_step, gp_minutes, gp_rate, gp_allowance, gp_files.download)
