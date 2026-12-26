#@title Evaluate a verified original-schedule checkpoint on the balanced or full panel
panel_minutes = 0 #@param {type:"integer"}
paper_panel = "balanced" #@param ["balanced","paper"]
model_file_sha256 = "" #@param {type:"string"}
panel_units = 0.0 #@param {type:"number"}
panel_rate = 1.32 #@param {type:"number"}
prior_minutes = 0 #@param {type:"integer"}
if panel_minutes:
    import hashlib, json, shutil
    assert 0 < panel_minutes <= 90 and device == "cuda"
    validation_file = (NOTEBOOK_HOME / "SelectPFN_Budget.ipynb").read_bytes()
    assert hashlib.sha256(validation_file).hexdigest() == "f691e3e87416f8e3d0850644160401a565b7f481a47b3a99a59ed30f9947f04f"
    source_model = RUN_HOME / "paper/checkpoints/main-0"
    weight_name = "model-80000.pt"
    assert hashlib.sha256((source_model / weight_name).read_bytes()).hexdigest() == model_file_sha256
    assert json.loads((source_model / "config.json").read_text())["steps"] == 80000
    validation_cells = json.loads(validation_file)["cells"]
    panel_env = globals().setdefault("panel_env", {"NOTEBOOK_HOME": NOTEBOOK_HOME / "paper-evaluation"})
    exec("".join(validation_cells[1]["source"]), panel_env)
    panel_env.update(profile="paper", models="main-0", stage="evaluate", panel=paper_panel, dry_run=False, session_minutes=panel_minutes, units_for_this_runtime=panel_units, displayed_units_per_hour=panel_rate, already_connected_minutes=prior_minutes)
    exec("".join(validation_cells[3]["source"]), panel_env)
    panel_target = panel_env["RUN_DIR"] / "checkpoints/main-0"
    panel_target.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "training.jsonl", weight_name):
        target = panel_target / name
        if not target.exists():
            shutil.copyfile(source_model / name, target)
        assert target.read_bytes() == (source_model / name).read_bytes()
    for index in (4, 5, 6, 7):
        exec("".join(validation_cells[index]["source"]), panel_env)
else:
    print("Paper evaluation disabled.")
