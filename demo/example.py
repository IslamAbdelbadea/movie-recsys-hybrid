"""Run the demo path offline and print a top-10, plus its latency."""
import time
from pathlib import Path

import numpy as np
from streamix_demo import StreamixDemo

demo = StreamixDemo(Path(__file__).resolve().parent.as_posix())
history = [(1, 5.0), (260, 4.0), (1196, 5.0), (1210, 5.0), (2571, 4.0), (7153, 5.0)]
out = demo.recommend(history, k=10)
print("history:", ", ".join(demo.titles[demo.pos[m]] for m, _ in history))
print()
print(out.to_string(index=False))

rng = np.random.default_rng(0)
pool = rng.choice(len(demo.items), size=200, replace=False)
times = []
for i in pool:
    hist = [(int(demo.items.movieId.values[j]), float(rng.integers(3, 6)))
            for j in rng.choice(len(demo.items), size=8, replace=False)]
    t = time.perf_counter(); demo.recommend(hist, k=10); times.append((time.perf_counter() - t) * 1000)
times = np.array(times)
print(f"\ntop-10 request: p50 {np.percentile(times,50):.2f} ms | p95 {np.percentile(times,95):.2f} ms "
      f"| over {len(times)} random 8-movie histories")
