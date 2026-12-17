"""Opt-in Quant-VideoGen KV storage, independent of weight/activation quantization."""
KV_MODES = ("off", "bf16-chunked", "qvg-int2", "qvg-int4")


def add_kv_options(parser, *, benchmark=False):
    if benchmark:
        parser.add_argument("--kv-cache-modes", nargs="+", choices=KV_MODES, default=["off"],
                            help="Compare these KV modes for each quantized model; BF16 reference stays raw")
    else:
        parser.add_argument("--kv-cache", choices=KV_MODES, default="off",
                            help="off uses BF16 KV storage; local-attn-size controls history; QVG packs historical cache")
    parser.add_argument("--kv-quant-factor", type=int, default=1)
    parser.add_argument("--kv-keep-recent-chunks", type=int, default=1)
    parser.add_argument("--kv-block-size", type=int, choices=(16,32,64,128), default=16)
    parser.add_argument("--kv-centroids", type=int, default=256)
    parser.add_argument("--kv-prq-stages", type=int, default=2)
    parser.add_argument("--kv-kmeans-iters", type=int, default=4)


def attention_context(args):
    window=getattr(args,"local_attn_size",-1)
    sink=getattr(args,"sink_size",0)
    return dict(mode="full" if window==-1 else "windowed",
                window_latent_frames=window,sink_latent_frames=sink)


def validate_kv_options(args, mode=None):
    mode = mode or getattr(args, "kv_cache", "off")
    if mode not in KV_MODES:
        raise ValueError("Unknown KV cache mode")
    if args.kv_quant_factor < 1 or args.kv_keep_recent_chunks < 0:
        raise ValueError("KV quant factor must be positive and recent chunks nonnegative")
    if not 1 <= args.kv_centroids <= 256 or not 1 <= args.kv_prq_stages <= 4 or args.kv_kmeans_iters < 1:
        raise ValueError("KV requires 1..256 centroids, 1..4 PRQ stages and positive iterations")
    window=getattr(args,"local_attn_size",-1)
    sink=getattr(args,"sink_size",0)
    chunk=getattr(args,"chunk_size",4)
    if window != -1:
        if chunk < 1 or not 0 <= sink <= chunk or window-sink < chunk:
            raise ValueError("KV window must hold the sink and at least one whole current chunk")
        if getattr(args,"require_full_kv",False):
            raise ValueError("--require-full-kv forbids a finite KV window")
        if getattr(args,"infer_mode","causal_fast") != "causal_fast":
            raise ValueError("Windowed KV requires causal_fast")
        if mode.startswith("qvg-") and (args.kv_quant_factor+args.kv_keep_recent_chunks)*chunk > window-sink:
            raise ValueError("KV compression span and protected history must fit the recent window")
    if mode != "off":
        if getattr(args, "require_full_kv", False):
            raise ValueError("--require-full-kv requires --kv-cache off")
        if getattr(args, "infer_mode", "causal_fast") != "causal_fast":
            raise ValueError("Optional KV compression currently requires causal_fast")
        if getattr(args, "command", "infer") not in ("bf16", "infer", "infer_tracer"):
            raise ValueError("Optional KV compression is inference-only")
        if getattr(args, "max_attention_size", None) is not None:
            raise ValueError("Use local_attn_size for physical KV eviction, not max_attention_size")


def kv_protocol(args, mode):
    history=attention_context(args)["mode"]
    if mode == "off":
        return "full_raw_bf16" if history=="full" else dict(mode="off",history=history,quantized=False)
    if mode == "bf16-chunked":
        return {"mode": mode, "history": history, "quantized": False}
    return dict(mode=mode, history=history, quantized=True,
        quant_type="triton-nstages-kmeans-"+mode.removeprefix("qvg-"),
        quant_factor=args.kv_quant_factor, quant_keep_recent_chunks=args.kv_keep_recent_chunks,
        quant_block_size=args.kv_block_size, cache_num_k_centroids=args.kv_centroids,
        cache_num_v_centroids=args.kv_centroids, num_prq_stages=args.kv_prq_stages,
        kmeans_max_iters=args.kv_kmeans_iters, asymmetric=False, quant_sink_keep_chunks=0)


def make_kv_config(args):
    mode = getattr(args, "kv_cache", "off")
    if mode == "off":
        return False, None
    validate_kv_options(args, mode)
    from quant_videogen.sim.quant.quantize_config import QuantizeConfig
    if mode == "bf16-chunked":
        return True, QuantizeConfig(quant_type="none", quant_factor=args.kv_quant_factor)
    options=kv_protocol(args,mode)
    return True, QuantizeConfig(**{k:v for k,v in options.items() if k not in ("mode","history","quantized")})


def kv_runner_flags(args, mode):
    flags=["--kv-cache",mode]
    for name in ("kv_quant_factor","kv_keep_recent_chunks","kv_block_size","kv_centroids","kv_prq_stages","kv_kmeans_iters"):
        flags += ["--"+name.replace("_","-"),str(getattr(args,name))]
    if mode == "off" and getattr(args,"local_attn_size",-1)==-1:
        flags.append("--require-full-kv")
    return flags
