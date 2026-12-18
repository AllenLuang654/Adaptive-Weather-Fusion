"""Benchmark just the pointwise gate on preassembled CPU features."""

import platform
import time

import numpy as np

from study import gate, torch, write

torch.manual_seed(11)
rows = []
with torch.no_grad():
    for n in (2048, 29040):
        net = gate().eval()
        x = torch.randn(n, 9)
        for _ in range(25):
            net(x)
        samples = []
        for j in range(200):
            t = time.perf_counter()
            net(x)
            samples.append((time.perf_counter() - t) * 1000)
        rows.append(
            dict(
                cells=n,
                params=sum(p.numel() for p in net.parameters()),
                arch=platform.machine(),
                torch=torch.__version__,
                threads=torch.get_num_threads(),
                median_ms=np.median(samples),
                p95_ms=np.percentile(samples, 95),
            )
        )
write("timing.csv", rows)
