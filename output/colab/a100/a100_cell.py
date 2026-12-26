#@title SelectPFN · A100 · essais isolés et reprise vérifiée
a100_mode = "idle" #@param {type:"string"}
a100_minutes = 0 #@param {type:"integer"}
a100_step = 48067 #@param {type:"integer"}
if a100_mode != "idle":
    import hashlib, zipfile, runpy
    from pathlib import Path
    from google.colab import files as a100_files
    a100_zip = Path("/content/SelectPFN-A100-48067.zip")
    a100_hash = "387b3252b18205690d3ba37c3f797ceb0317b4b50af13dc0c329117d3e608272"
    with a100_zip.open("rb") as src:
        assert hashlib.file_digest(src, "sha256").hexdigest() == a100_hash
    a100_dir = a100_zip.parent / ("a100-" + a100_hash[:14])
    a100_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(a100_zip) as pack:
        for member in pack.namelist():
            item = a100_dir / member
            assert item.resolve().is_relative_to(a100_dir.resolve())
            item.parent.mkdir(exist_ok=True, parents=True)
            if not item.exists():
                item.write_bytes(pack.read(member))
            assert item.read_bytes() == pack.read(member)
    runpy.run_path(str(a100_dir/"a100_session.py"))["execute"](a100_dir, a100_mode, a100_minutes, a100_step, a100_files.download)
else:
    print("A100 désactivé. Aucune étape lancée.")
