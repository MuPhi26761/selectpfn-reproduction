#@title Recover a complete, verified run in a fresh session before continuing
restore_kit = "" #@param {type:"string"}
restore_sha256 = "" #@param {type:"string"}
if restore_kit:
    import hashlib, zipfile
    from pathlib import Path
    if Path(restore_kit).name != restore_kit or not restore_kit.endswith(".zip"):
        raise ValueError("Supply the filename of the recovery ZIP in the Files panel")
    kit = NOTEBOOK_HOME / restore_kit
    with kit.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == restore_sha256
    permitted = {"segment.zip", "check_colab.py", "restore_host.py", "colab_segment.py", "run_studies.py", "fast_eval.py"}
    with zipfile.ZipFile(kit) as z:
        assert set(z.namelist()) == permitted and len(z.namelist()) == len(permitted)
        for key in sorted(permitted):
            dest = NOTEBOOK_HOME / key
            if dest.is_symlink() or (dest.exists() and dest.read_bytes() != z.read(key)):
                raise FileExistsError(dest)
            if not dest.exists():
                dest.write_bytes(z.read(key))
    segment = NOTEBOOK_HOME / "segment.zip"
    with segment.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    run_python(NOTEBOOK_HOME / "restore_host.py", segment, "--work", RUN_HOME,
               "--sha256", digest, "--profile", profile, "--name", model_run)
    print("Verified and restored", restore_kit)
else:
    print("No recovery requested.")
