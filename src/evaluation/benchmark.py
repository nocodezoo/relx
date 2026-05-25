"""Benchmark suite for RELX evaluation."""

from typing import Optional
import torch
from pathlib import Path
import json
import time
from .metrics import RELXMetrics


class RELXBenchmark:
    """
    Full benchmark suite for RELX — measures speed, quality, and memory.
    """

    def __init__(
        self,
        model,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        output_dir: str = "./benchmark_results",
    ):
        self.model = model
        self.device = device
        self.model.eval()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def benchmark_latency(
        self,
        image: torch.Tensor,
        motion,
        num_runs: int = 100,
        warmup_runs: int = 10,
    ) -> dict:
        """
        Measure inference latency.

        Args:
            image: [1, 3, H, W] tensor
            motion: KenBurnsMotion instance
            num_runs: number of timing runs
            warmup_runs: warmup iterations before timing

        Returns:
            dict with latency statistics
        """
        import time

        # Warmup
        for _ in range(warmup_runs):
            _ = self.model(image, motion)

        torch.cuda.synchronize() if self.device == "cuda" else None

        latencies = []
        for _ in range(num_runs):
            start = time.perf_counter()
            _ = self.model(image, motion)
            torch.cuda.synchronize() if self.device == "cuda" else None
            latencies.append((time.perf_counter() - start) * 1000)

        latencies = sorted(latencies)

        return {
            "mean_ms": sum(latencies) / len(latencies),
            "median_ms": latencies[len(latencies) // 2],
            "p95_ms": latencies[int(len(latencies) * 0.95)],
            "p99_ms": latencies[int(len(latencies) * 0.99)],
            "min_ms": min(latencies),
            "max_ms": max(latencies),
        }

    def benchmark_throughput(
        self,
        batch_size: int,
        num_frames: int = 8,
        image_size: int = 512,
        duration_s: float = 10.0,
    ) -> dict:
        """
        Measure throughput at given batch size.
        """
        images = torch.randn(batch_size, 3, image_size, image_size, device=self.device)

        from ..relx.motion import sample_random_motion
        motions = [sample_random_motion() for _ in range(batch_size)]

        # Warmup
        for i in range(3):
            _ = self.model(images[i:i+1], motions[i])

        torch.cuda.synchronize() if self.device == "cuda" else None

        start = time.perf_counter()
        for i in range(batch_size):
            _ = self.model(images[i:i+1], motions[i])
        torch.cuda.synchronize() if self.device == "cuda" else None

        total_time = time.perf_counter() - start
        clips_per_second = batch_size / total_time

        return {
            "batch_size": batch_size,
            "total_time_s": total_time,
            "clips_per_second": clips_per_second,
        }

    def benchmark_memory(self) -> dict:
        """Measure peak GPU memory usage."""
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()

            # Allocate
            dummy = torch.randn(1, 3, 512, 512, device=self.device)
            from ..relx.motion import sample_random_motion
            mot = sample_random_motion()
            _ = self.model(dummy, mot)

            peak_mem_bytes = torch.cuda.max_memory_allocated()
            peak_mem_gb = peak_mem_bytes / (1024**3)

            return {
                "peak_memory_gb": peak_mem_gb,
                "peak_memory_bytes": peak_mem_bytes,
            }
        return {"peak_memory_gb": 0, "peak_memory_bytes": 0}

    def run_full_benchmark(
        self,
        test_images: list,
        test_motions: list,
        num_runs: int = 50,
    ) -> dict:
        """
        Run complete benchmark suite and save results.
        """
        results = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

        # Latency
        image_tensor = test_images[0].unsqueeze(0).to(self.device)
        latencies = self.benchmark_latency(image_tensor, test_motions[0], num_runs=num_runs)
        results["latency"] = latencies
        print(f"Latency: {latencies['mean_ms']:.2f}ms mean, {latencies['p95_ms']:.2f}ms p95")

        # Memory
        mem = self.benchmark_memory()
        results["memory"] = mem
        print(f"Peak memory: {mem['peak_memory_gb']:.2f}GB")

        # Throughput
        for bs in [1, 2, 4, 8]:
            throughput = self.benchmark_throughput(batch_size=bs)
            results[f"throughput_bs{bs}"] = throughput
            print(f"Throughput (BS={bs}): {throughput['clips_per_second']:.2f} clips/s")

        # Save results
        output_path = self.output_dir / "benchmark_results.json"
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

        print(f"\nResults saved to {output_path}")
        return results