#@title Use native mixed precision on T4 in the original Colab notebook
if device == "cuda" and torch.cuda.get_device_capability(0)[0] < 8:
    for mod in ("train", "inference"):
        src = PROJECT / "selectpfn" / (mod + ".py")
        old = "torch.cuda.is_bf16_supported()"
        new = "torch.cuda.get_device_capability(0)[0] >= 8"
        code = src.read_text()
        assert code.count(old) + code.count(new) == 1
        updated = code.replace(old, new)
        compile(updated, str(src), "exec")
        if updated != code:
            src.write_text(updated)
        print(mod, hashlib.sha256(src.read_bytes()).hexdigest())
    print("T4 training uses scaled FP16. Inference defaults to FP32.")
else:
    print("Retained default precision.")
