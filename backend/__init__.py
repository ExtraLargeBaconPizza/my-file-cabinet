__all__ = []

try:
    # Import onnxruntime before pyarrow/pandas load their native DLLs. On Windows,
    # loading onnxruntime after pyarrow can trigger a native access violation.
    import onnxruntime as _onnxruntime  # noqa: F401
except Exception:
    pass
