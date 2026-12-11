"""Shared CPU memory diagnostics (decimal MB, sampled RSS)."""
import threading
import psutil


RSS_POLL_INTERVAL_S = 0.005


class RSSMonitor:
    def __init__(self, poll_interval_s=RSS_POLL_INTERVAL_S):
        self.poll_interval_s = poll_interval_s

    def __enter__(self):
        self.proc=psutil.Process(); self.base=self.peak=self.proc.memory_info().rss
        self.stop=threading.Event()
        def sample():
            while not self.stop.wait(self.poll_interval_s):
                self.peak=max(self.peak,self.proc.memory_info().rss)
        self.thread=threading.Thread(target=sample,daemon=True); self.thread.start()
        return self
    def __exit__(self,*_):
        self.stop.set(); self.thread.join(); self.peak=max(self.peak,self.proc.memory_info().rss)
    def fields(self):
        return dict(cpu_baseline_rss_mb=self.base/1e6,cpu_peak_rss_mb=self.peak/1e6,
                    cpu_incremental_peak_rss_mb=max(0,self.peak-self.base)/1e6)


def synchronize(device):
    import torch
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)

