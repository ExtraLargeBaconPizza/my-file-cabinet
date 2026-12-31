from __future__ import annotations

from pathlib import Path

from backend.inference.llama_server import (
    ServerLaunchConfig,
    build_llama_server_command,
    choose_context_size,
    parse_eval_tokens_per_second,
    parse_offload_status,
)


def test_build_llama_server_command_flags():
    cfg = ServerLaunchConfig(
        model_path=Path('C:/models/model.gguf'),
        host='127.0.0.1',
        port=8081,
        n_ctx=16384,
        n_gpu_layers=999,
        flash_attention=True,
        cache_type_k='q8_0',
        cache_type_v='q8_0',
        parallel=1,
        fit_off=True,
        no_mmap=True,
        load_mode='none',
    )
    cmd = build_llama_server_command(Path('C:/bin/llama-server.exe'), cfg)
    joined = ' '.join(cmd)
    assert '-ngl 999' in joined
    assert '-fa on' in joined
    assert '-ctk q8_0' in joined
    assert '-ctv q8_0' in joined
    assert '--parallel 1' in joined
    assert '--fit off' in joined
    assert '--no-mmap' in joined
    assert '--load-mode none' in joined
    assert '-c 16384' in joined


def test_choose_context_size_fits_safe_vram():
    # 5GB weights + 0.6 buffer leaves room for 8k/16k but not 32k/64k with our rough estimator
    res = choose_context_size(safe_vram_gb=12.0, model_file_size_bytes=5 * 1024**3, compute_buffer_gb=0.6)
    assert res['chosen_n_ctx'] in {8192, 16384, 32768, 65536}
    # ensure chosen candidate fits
    chosen = [c for c in res['candidates'] if c['n_ctx'] == res['chosen_n_ctx']][0]
    assert chosen['fits'] is True


def test_build_llama_server_command_moe_offload_flags():
    cfg = ServerLaunchConfig(
        model_path=Path('C:/models/qwen4.gguf'),
        n_ctx=32768,
        n_gpu_layers=999,
        n_cpu_moe=19,
        moe_cache_mib=256,
        cache_type_k='q8_0',
        cache_type_v='q8_0',
    )
    cmd = build_llama_server_command(Path('C:/bin/llama-server.exe'), cfg)
    joined = ' '.join(cmd)
    assert '-ngl 999' in joined
    assert '--n-cpu-moe 19' in joined
    assert '--moe-cache-mib 256' in joined
    assert '-c 32768' in joined


def test_parse_offload_status():
    ok = parse_offload_status('llama_init_from_model: offloaded 41/41 layers to GPU')
    assert ok == {'verified': True, 'offloaded': 41, 'total': 41}
    bad = parse_offload_status('offloaded 20/41 layers to GPU')
    assert bad['verified'] is False
    none = parse_offload_status('no match')
    assert none['verified'] is False


def test_parse_eval_tokens_per_second_ignores_prompt_timing():
    gen = 'llama_perf_context_print:        eval time =     850.12 ms /    50 tokens (   17.00 ms per token,    58.81 tokens per second)'
    prompt = 'llama_perf_context_print: prompt eval time =    120.00 ms /    20 tokens (    6.00 ms per token,   166.67 tokens per second)'
    assert parse_eval_tokens_per_second(gen) == 58.81
    assert parse_eval_tokens_per_second(prompt) is None
    assert parse_eval_tokens_per_second('no timings') is None


def test_inference_manager_suspends_server_for_ingestion():
    import threading
    from backend.inference.manager import InferenceManager

    mgr = object.__new__(InferenceManager)
    mgr._start_lock = threading.Lock()
    mgr._state = {"server_phase": "running", "suspended_for_ingestion": False}

    class FakeSupervisor:
        def __init__(self):
            self.running = True
            self.stopped = False
        def is_running(self):
            return self.running
        def stop(self):
            self.stopped = True
            self.running = False

    mgr.supervisor = FakeSupervisor()
    res = mgr.suspend_for_ingestion()
    assert res == {"ok": True, "suspended": True}
    assert mgr.supervisor.stopped is True
    assert mgr._state["server_phase"] == "suspended"
    assert mgr._state["suspended_for_ingestion"] is True
