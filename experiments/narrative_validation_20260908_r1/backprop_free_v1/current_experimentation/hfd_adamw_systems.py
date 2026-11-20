"""REVERSE-MODE ADAMW CONTROLS ONLY. Never imported by HFD core."""
import torch
import torch.nn.functional as F


def fused_adam(model,lr,capturable=False,fused=True):
    return torch.optim.AdamW([
        {'params':[p for p in model.parameters() if p.ndim>1],'weight_decay':.01},
        {'params':[p for p in model.parameters() if p.ndim==1],'weight_decay':0.}],
        lr=lr,betas=(.9,.999),eps=1e-8,fused=fused,capturable=capturable)


class AdamWSystem:
    def __init__(self,model,replay=False,fused=True):
        self.model=model;model.requires_grad_(True)
        self.replay=replay;self.initialized=False;self.steps=0
        if replay:
            self.lr=torch.tensor(.001,device=next(model.parameters()).device)
            self.host_lr=torch.empty((),dtype=torch.float32,pin_memory=True)
        else:self.lr=.001
        self.optimizer=fused_adam(model,self.lr,capturable=replay,fused=fused)

    def _body(self):
        self.optimizer.zero_grad(set_to_none=True)
        self.logits=self.model(self.images)
        self.loss=F.cross_entropy(self.logits,self.targets,label_smoothing=.05)
        self.loss.backward()  # ADAMW CONTROL ONLY
        self.optimizer.step()

    def prepare(self,images,targets):
        if self.initialized:return
        if not images.is_cuda:raise RuntimeError('Local CUDA GPU required')
        self.images=images.clone();self.targets=targets.clone()
        if self.replay:
            params=list(self.model.parameters());saved=[p.detach().clone() for p in params]
            current=torch.cuda.current_stream(images.device);warm=torch.cuda.Stream(device=images.device)
            warm.wait_stream(current)
            with torch.cuda.stream(warm):
                for _ in range(3):self._body()
            current.wait_stream(warm)
            def reset():
                with torch.no_grad():
                    for p,v in zip(params,saved):p.copy_(v)
                    for state in self.optimizer.state.values():
                        for value in state.values():
                            if torch.is_tensor(value):value.zero_()
            reset();self.optimizer.zero_grad(set_to_none=True)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):self._body()
            reset();torch.cuda.synchronize(images.device)
        self.initialized=True

    def step(self,images,targets,lr):
        if self.replay:
            self.prepare(images,targets)
            if (images.shape!=self.images.shape or targets.shape!=self.targets.shape
                or images.device!=self.images.device or targets.device!=self.targets.device
                or images.dtype!=self.images.dtype or targets.dtype!=self.targets.dtype):
                raise ValueError('Captured batch shape/device/dtype mismatch')
            self.images.copy_(images);self.targets.copy_(targets)
            self.host_lr.fill_(lr);self.lr.copy_(self.host_lr,non_blocking=False)
            self.graph.replay()
        else:
            self.images=images;self.targets=targets
            for group in self.optimizer.param_groups:group['lr']=lr
            self._body()
        self.steps+=1
        return self.logits
