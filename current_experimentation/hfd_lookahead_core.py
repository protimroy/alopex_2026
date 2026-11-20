"""Eight-frame direction queue with captured RNG/refill and captured copies.

Frames retain canonical RNG order. The producer RNG runs ahead of consumption;
queue contents and cursor are part of state, not a replacement RNG algorithm.
"""
import time
import torch
import hfd_final_core as c
from hfd_directions_core import DirectionGraphHFDOptimizer,fill_frames


class LookaheadGraphHFDOptimizer(DirectionGraphHFDOptimizer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.lookahead=8;self.queue_ready=False;self.refills=0

    @torch.no_grad()
    def prepare(self,images,targets):
        super().prepare(images,targets)
        if self.queue_ready:return
        start=time.perf_counter()
        ranks=self.credit.ranks
        if len(set(ranks))!=1:raise ValueError('Uniform ranks required for bounded queue')
        self.queue=torch.empty((self.lookahead,len(ranks),self.model.width,ranks[0]),
                               device=images.device,dtype=torch.float32)
        self.frames=[[self.queue[t,i] for i in range(len(ranks))] for t in range(self.lookahead)]
        rng=self.credit.rng.get_state().clone()
        current=torch.cuda.current_stream(images.device);warm=torch.cuda.Stream(device=images.device)
        warm.wait_stream(current)
        with torch.cuda.stream(warm),c.forward_only_guard():
            self._refill_body()
        current.wait_stream(warm)
        self.credit.rng.set_state(rng)
        self.refill_graph=torch.cuda.CUDAGraph()
        self.refill_graph.register_generator_state(self.credit.rng)
        with c.forward_only_guard(),torch.cuda.graph(self.refill_graph):self._refill_body()
        # Outside capture, restore producer to the first unconsumed direction.
        self.credit.rng.set_state(rng)
        self.copy_graphs=[]
        for frame in self.frames:
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for dst,src in zip(self.static_directions,frame):dst.copy_(src)
            self.copy_graphs.append(graph)
        torch.cuda.synchronize(images.device)
        self.cursor=self.lookahead;self.queue_ready=True
        self.setup_seconds+=time.perf_counter()-start

    def _refill_body(self):
        for frame in self.frames:fill_frames(self.credit,frame)

    def fill_directions(self):
        if self.cursor==self.lookahead:
            self.refill_graph.replay();self.cursor=0;self.refills+=1
        self.copy_graphs[self.cursor].replay()
        self.cursor+=1
