"""Deferred D2H candidate; same owning FLOW loss and original CPU reductions.

Requires the independent run's frozen source on PYTHONPATH. Before DDP wrapping,
replace install_flow_audit(head) with install_deferred_flow_audit(head). Keep
set_context(...) per microbatch, consume_update() at the optimizer boundary,
aggregate_updates(...), all FLOW fields and every existing validation unchanged.

Only detached residual tensors are retained: no autograd graph or RNG use.
One concatenated native-dtype D2H is performed per update, then the ORIGINAL
FlowAudit.record does CPU float64 conversion and the original per-micro/task
reduction order. No GPU SSE reduction or collective reduction order is changed.

The trainer's per-microbatch bool(isfinite(loss)) still synchronizes separately;
this module does not remove or postpone numerical safety checks.
"""
import time
import torch

from robotwin_adapt.stage_metrics import (
    FlowAudit, _partition, aggregate_updates,
    install_flow_audit as _install_original,
)


class DeferredFlowAudit(FlowAudit):
    def __init__(self):
        super().__init__()
        self.pending=[]
        self._profile=dict(record_seconds=0.,d2h_wait_and_copy_seconds=0.,cpu_reduction_seconds=0.,
                           consumed_updates=0,recorded_forwards=0,peak_pending_tensor_bytes=0)
        self._pending_bytes=0

    def record(self, element_loss):
        started=time.perf_counter()
        if self.context is None:raise RuntimeError('set_context is required before every model forward')
        context=self.context
        original,horizon=context['padding'].shape
        if element_loss.ndim!=3 or tuple(element_loss.shape[1:])!=(horizon,16) or element_loss.shape[0]%original:
            raise RuntimeError('Actual action-head shape does not match audit context')
        # No .cpu(), .numpy(), .item(), reduction, or RNG draw in the hot forward.
        residual=element_loss.detach()
        self.context=None
        self.pending.append((residual,context))
        self._pending_bytes+=residual.numel()*residual.element_size()
        self._profile['recorded_forwards']+=1
        self._profile['peak_pending_tensor_bytes']=max(self._profile['peak_pending_tensor_bytes'],self._pending_bytes)
        self._profile['record_seconds']+=time.perf_counter()-started

    def consume_update(self):
        if self.context is not None:raise RuntimeError('Audit context was set but not consumed by the owning forward')
        if not self.pending:return super().consume_update()
        pending=self.pending
        reference=pending[0][0]
        if any(tensor.device!=reference.device or tensor.dtype!=reference.dtype for tensor,_ in pending):
            raise RuntimeError('One update must use one residual device/dtype; do not silently reorder mixed streams')
        started=time.perf_counter()
        flat=torch.cat([tensor.reshape(-1) for tensor,_ in pending],dim=0)
        # Blocking only HERE. A float32/bfloat16 value converts exactly to FP64
        # later, so moving conversion to CPU does not change finite residuals.
        host=flat.to(device='cpu')
        self._profile['d2h_wait_and_copy_seconds']+=time.perf_counter()-started
        started=time.perf_counter()
        offset=0
        try:
            for tensor,context in pending:
                count=tensor.numel()
                cpu_residual=host[offset:offset+count].reshape(tensor.shape)
                offset+=count
                self.context=context
                super().record(cpu_residual)
            result=super().consume_update()
        finally:
            self.context=None
            self.pending=[]
            self._pending_bytes=0
        self._profile['cpu_reduction_seconds']+=time.perf_counter()-started
        self._profile['consumed_updates']+=1
        return result

    def profile_snapshot(self):
        return dict(self._profile,pending_forwards=len(self.pending),pending_tensor_bytes=self._pending_bytes,
            timing_scope='D2H timer includes waiting for earlier GPU work; not isolated transfer bandwidth')


def install_deferred_flow_audit(head):
    """Install the existing AST-checked owning loss, replacing only audit storage."""
    original=_install_original(head)
    deferred=DeferredFlowAudit()
    deferred.source_binding=original.source_binding
    head._stage_flow_audit=deferred
    return deferred
