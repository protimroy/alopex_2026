"""Fused Hadamard direction construction; canonical RNG draws and sampled HFD."""
import torch
import triton
import triton.language as tl
import hfd_final_core as c
from hfd_sample_core import SampleGraphHFDOptimizer


@triton.jit
def fill_direction(H,ROWS,SIGNS,OUT,W:tl.constexpr,R:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    mask=i<W*R
    row=i//R;column=i%R
    selected=tl.load(ROWS+column,mask,other=0)
    sign=tl.load(SIGNS+row,mask,other=0).to(tl.float32)*2.-1.
    value=tl.load(H+row*W+selected,mask,other=0)*sign
    tl.store(OUT+i,value,mask)


@torch.no_grad()
def fill_frames(credit,destinations,emulate_cpu=False):
    width=credit.model.width;device=credit.model.inp.weight.device
    for rank,out in zip(credit.ranks,destinations):
        # Exactly the canonical calls/order/dtypes. No alternate random algorithm.
        rows=torch.randperm(width,device=device,generator=credit.rng)[:rank]
        signs=torch.randint(0,2,(width,),device=device,generator=credit.rng)
        if emulate_cpu:out.copy_(credit.H[:,rows]*(2*signs.float()-1)[:,None])
        else:
            if not out.is_cuda:raise RuntimeError('CUDA required')
            fill_direction[(triton.cdiv(width*rank,256),)](credit.H,rows,signs,out,width,rank,256)


class DirectionGraphHFDOptimizer(SampleGraphHFDOptimizer):
    @torch.no_grad()
    def step(self,images,targets,lr):
        with c.forward_only_guard():
            self.prepare(images,targets)
            if (images.shape!=self.static_images.shape or targets.shape!=self.static_targets.shape
                or images.device!=self.static_images.device or targets.device!=self.static_targets.device
                or images.dtype!=self.static_images.dtype or targets.dtype!=self.static_targets.dtype):
                raise ValueError('Captured batch shape/device/dtype mismatch')
            self.sample_indices()
            self.copy_inputs(images,targets)
            self.fill_directions()
            self.update_controls(lr)
            self.replay_body()
            assert all(p.grad is None and not p.requires_grad for p in self.model.parameters())
            return self.logits

    def sample_indices(self):
        if self.measurement_examples<len(self.static_targets):
            fresh=torch.randperm(len(self.static_targets),device=self.static_targets.device,generator=self.sample_rng)[:self.measurement_examples]
            self.static_indices.copy_(fresh)

    def copy_inputs(self,images,targets):
        self.static_images.copy_(images);self.static_targets.copy_(targets)

    def fill_directions(self):
        fill_frames(self.credit,self.static_directions)

    def update_controls(self,lr):
        self.steps+=1;self.actuator.set_controls(self.steps,lr)

    def replay_body(self):
        if self.use_replay:self.graph.replay()
        else:self._body()


def offline_compile():
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    result=triton.compile(ASTSource(fill_direction,
        {'H':'*fp32','ROWS':'*i64','SIGNS':'*i64','OUT':'*fp32'},
        constexprs={'W':512,'R':16,'BLOCK':256}),target=GPUTarget('cuda',86,32))
    assert result.asm['cubin']
    print('PASS: fused direction kernel compiles for sm86')
