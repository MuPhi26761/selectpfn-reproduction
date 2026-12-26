#@title Validate the budget notebook in its own workspace
adapt_minutes = 0 #@param {type:"integer"}
if adapt_minutes:
    import hashlib, json
    assert 0 < adapt_minutes <= 60
    assert device == "cuda"
    adapt_raw = (NOTEBOOK_HOME / "SelectPFN_Budget.ipynb").read_bytes()
    assert hashlib.sha256(adapt_raw).hexdigest() == "f691e3e87416f8e3d0850644160401a565b7f481a47b3a99a59ed30f9947f04f"
    adapt_cells = json.loads(adapt_raw)["cells"]
    adapt_env = globals().setdefault("adapt_env", {"NOTEBOOK_HOME": NOTEBOOK_HOME / "budget-validation"})
    exec("".join(adapt_cells[1]["source"]), adapt_env)
    adapt_env.update(models="main-0", dry_run=False, session_minutes=adapt_minutes, units_for_this_runtime=6.0, displayed_units_per_hour=1.32, already_connected_minutes=150)
    for adapt_index in (3, 4, 5, 6, 7):
        exec("".join(adapt_cells[adapt_index]["source"]), adapt_env)
else:
    print("Budget validation disabled.")
