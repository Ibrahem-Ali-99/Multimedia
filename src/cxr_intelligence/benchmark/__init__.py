__all__ = ["run_full_benchmark"]


def __getattr__(name: str):
    if name == "run_full_benchmark":
        from cxr_intelligence.benchmark.comparison import run_full_benchmark
        return run_full_benchmark
    raise AttributeError(name)
