def roofline(flops: float, bytes_moved: float, peak_tflops: float, bandwidth_gbps: float) -> dict:
    """
    Returns intensity, ridge, attainable_tflops, bound and time_us for a kernel on a GPU.
    """
    intensity = flops / bytes_moved
    ridge = (peak_tflops * pow(10, 12)) / (bandwidth_gbps * pow(10, 9))
    IW = (intensity * bandwidth_gbps) / 1000
    attainable_tflops = min(peak_tflops, IW)
    time_us = (flops / (attainable_tflops * pow(10, 12))) * pow(10, 6)
    bound = "memory" if intensity < ridge else "compute"
    return {"intensity": intensity, "ridge": ridge, "attainable_tflops":attainable_tflops, "bound": bound, "time_us": time_us}