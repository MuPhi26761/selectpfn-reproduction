#@title Run additional studies on a restored runtime and save a verified export
batch_minutes = 0 #@param {type:"number"}
batch_profile = "paper" #@param ["paper","short","check"]
batch_stage = "evaluate" #@param ["train","ranking","prediction","evaluate","all","gp_first"]
batch_models = "main-0" #@param {type:"string"}
batch_studies = "auto" #@param {type:"string"}
batch_cpu = "" #@param {type:"string"}
batch_workers = 3 #@param {type:"integer"}
batch_limit = 0 #@param {type:"integer"}
batch_micro = 380000 #@param {type:"integer"}
if batch_minutes > 0:
    import datetime, hashlib, subprocess, zipfile, json
    from IPython.display import clear_output
    for script,expected in {
        "run_studies.py":"824c561efb228cb1aabd41e08e44edafcac38d1b1433028c610544a61fd8f6ba",
        "colab_segment.py":"5d22a8cd02136bd41e86b199ff7dd7dc97f569c90ac8259afdfb7d7454ac2f13",
        "fast_eval.py":"92714fca810e9baccbe0d37f0d6774aefb2a4b874daba45a4c0481e2f7b54426",
    }.items():
        assert hashlib.sha256((NOTEBOOK_HOME/script).read_bytes()).hexdigest()==expected
    if batch_profile!="check" and device!="cuda":
        raise RuntimeError("Choose a GPU runtime for training.")
    bbase = RUN_HOME/batch_profile
    bbase.mkdir(exist_ok=True,parents=True)
    bargs = [sys.executable,"-u",NOTEBOOK_HOME/"run_studies.py","--work",RUN_HOME,
             "--profile",batch_profile,"--stage",batch_stage,"--models",batch_models,
             "--studies",batch_studies,"--device",device,"--minutes",batch_minutes,
             "--workers",batch_workers,"--micro-cells",batch_micro,"--limit",batch_limit,
             "--max-cells",320000,"--auto-memory","--fast-draws","--controls",batch_cpu]
    if batch_stage=="gp_first":
        assert batch_models=="gp" and batch_profile in ("paper","short","check")
        target={"paper":25000,"short":1250,"check":12}[batch_profile]
        bargs=[sys.executable,"-u",NOTEBOOK_HOME/"colab_segment.py","--work",RUN_HOME,
               "--profile",batch_profile,"--run","gp","--device",device,
               "--minutes",batch_minutes,"--workers",batch_workers,"--micro-cells",batch_micro,
               "--memory","--log-every",100,"--save-every",250,"--stop-after",target,"--controls",batch_cpu]
    print("Launching",batch_profile,batch_models,batch_stage,flush=True)
    with subprocess.Popen(list(map(str,bargs)),cwd=PROJECT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
        recent, job = [], ""
        try:
            for line in proc.stdout:
                s=line.rstrip()
                recent=(recent+[s])[-22:]
                with (bbase/"segments.log").open("a") as out:
                    print(s,file=out)
                if s.startswith("Starting "):
                    job=s
                if s.startswith("Starting ") or "ETA" in s or "s/step" in s or s.startswith("Waiting "):
                    clear_output(wait=True)
                    print(job, s, sep="\n", flush=True)
            result=proc.wait()
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
    finished=set()
    for c in sorted((bbase/"checkpoints").glob("*/config.json")):
        total_steps=json.loads(c.read_text())["steps"]
        if (c.parent/f"model-{total_steps}.pt").is_file():
            finished.add(c.parent.name)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    bdest=NOTEBOOK_HOME/f"SelectPFN-studies-{batch_profile}-{stamp}.zip"
    with zipfile.ZipFile(bdest,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for folder in (bbase/"checkpoints",bbase/"results",RUN_HOME/"cloud-controls"/"results"):
            for f in sorted(folder.rglob("*")):
                if f.is_symlink() or not f.is_file() or f.suffix not in (".json",".jsonl",".pt"):
                    continue
                if f.name=="latest.pt" and f.parent.name in finished:
                    continue
                z.write(f,f.relative_to(RUN_HOME))
    with bdest.open("rb") as fp:
        bsha=hashlib.file_digest(fp,"sha256").hexdigest()
    clear_output(wait=True)
    if result:
        print("\n".join(recent))
    print("Exit",result,bdest.name,bdest.stat().st_size,"bytes")
    print(bsha,flush=True)
    if on_colab:
        files.download(str(bdest))
else:
    print("No additional studies requested.")
