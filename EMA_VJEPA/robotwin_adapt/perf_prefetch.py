"""Bounded ordered CPU prefetch; never commits the training sampler.

Only for the current deterministic EpisodeDataset: no RNG draws/augmentation,
immutable source arrays/statistics/index, and each returned example independent
of the Dataset's one-episode cache. Workers never access a model or CUDA.

Install AFTER checkpoint restore:
    loader = OrderedBatchPrefetch(dataset, sampler, workers=1,
        prefetch_batches=2, max_batches=(stop_after-step)*accum,
        deterministic_dataset=True)
    try:
        indices, examples = loader.next_batch()  # in the microbatch loop
        # owning forward/backward, unchanged
        sampler.commit_batch(indices)           # owning trainer still commits
    finally:
        loader.close(require_committed=False)   # don't mask a training failure

Checkpoint only the existing committed sampler. On process restart discard
all prior futures/cache and construct a new loader from the restored sampler.
Future dispatch, completion and dequeue are not training/data progress.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import dataclass
import threading
import time


@dataclass
class _Ticket:
    sequence: int
    indices: tuple
    after_state: dict
    future: object


class OrderedBatchPrefetch:
    def __init__(self, dataset, committed_sampler, *, workers=1,
                 prefetch_batches=2, max_batches=None, deterministic_dataset=False):
        if deterministic_dataset is not True:
            raise ValueError('Explicit deterministic_dataset=True is required; global RNG use in worker threads is unsafe')
        if type(workers) is not int or workers<1 or type(prefetch_batches) is not int or prefetch_batches<1:
            raise ValueError('Positive integer workers and prefetch_batches required')
        if max_batches is not None and (type(max_batches) is not int or max_batches<0):
            raise ValueError('max_batches must be a nonnegative integer or None')
        self.dataset=dataset
        self.committed=committed_sampler
        self.lookahead=copy.copy(committed_sampler)
        self.lookahead.load_state_dict(copy.deepcopy(committed_sampler.state_dict()))
        self.max_batches=max_batches
        self.capacity=prefetch_batches
        self._thread_local=threading.local()
        self._stats_lock=threading.Lock()
        self._stats=dict(submitted_batches=0,returned_batches=0,observed_committed_batches=0,
                         fetched_batches=0,fetch_failures=0,fetch_seconds_sum=0.,dequeue_wait_seconds=0.,
                         max_queued_futures=0,worker_dataset_copies=0)
        self._queue=deque()
        self._active=None
        self._closed=False
        self._executor=ThreadPoolExecutor(max_workers=workers,thread_name_prefix='deterministic-data')
        try:self._fill()
        except BaseException:
            self.close(require_committed=False)
            raise

    def _worker_dataset(self):
        dataset=getattr(self._thread_local,'dataset',None)
        if dataset is None:
            dataset=copy.copy(self.dataset)
            # Current EpisodeDataset mutable fields; never share a changing cache.
            dataset.cached_path=None
            dataset.cached_data=None
            self._thread_local.dataset=dataset
            with self._stats_lock:self._stats['worker_dataset_copies']+=1
        return dataset

    def _fetch(self, indices):
        started=time.perf_counter()
        try:
            dataset=self._worker_dataset()
            examples=[dataset[index] for index in indices]
        except BaseException:
            with self._stats_lock:self._stats['fetch_failures']+=1
            raise
        else:
            with self._stats_lock:self._stats['fetched_batches']+=1
            return examples
        finally:
            with self._stats_lock:self._stats['fetch_seconds_sum']+=time.perf_counter()-started

    def _fill(self):
        while not self._closed and len(self._queue)<self.capacity:
            sequence=self._stats['submitted_batches']
            if self.max_batches is not None and sequence>=self.max_batches:break
            indices=tuple(self.lookahead.peek_batch())
            # This is the PRIVATE lookahead sampler, never self.committed.
            self.lookahead.commit_batch(indices)
            after_state=copy.deepcopy(self.lookahead.state_dict())
            future=self._executor.submit(self._fetch,indices)
            self._queue.append(_Ticket(sequence,indices,after_state,future))
            self._stats['submitted_batches']+=1
            self._stats['max_queued_futures']=max(self._stats['max_queued_futures'],len(self._queue))

    def _observe_previous_commit(self):
        if self._active is None:return
        if self.committed.state_dict()!=self._active.after_state:
            raise RuntimeError('Previous prefetched batch has not been committed exactly once by the owning trainer')
        self._stats['observed_committed_batches']+=1
        self._active=None

    def next_batch(self):
        if self._closed:raise RuntimeError('Prefetcher is closed; rebuild it after restore')
        self._observe_previous_commit()
        self._fill()
        if not self._queue:raise StopIteration('Authorized prefetch batch budget exhausted')
        ticket=self._queue[0]
        expected=tuple(self.committed.peek_batch())
        if ticket.indices!=expected:
            raise RuntimeError('Ordered prefetched indices differ from the next committed-sampler batch; discard queue and rebuild')
        started=time.perf_counter()
        examples=ticket.future.result()
        self._stats['dequeue_wait_seconds']+=time.perf_counter()-started
        self._queue.popleft()
        self._active=ticket
        self._stats['returned_batches']+=1
        self._fill()
        return list(ticket.indices),examples

    def stats_snapshot(self):
        with self._stats_lock:stats=dict(self._stats)
        stats.update(queued_futures=len(self._queue),inflight_returned_batch=self._active is not None,
                     progress_scope='Dispatch/fetch/dequeue counters are not committed training progress',
                     fetch_time_scope='Sum of worker wall times; overlaps training and other workers')
        return stats

    def close(self, *, require_committed=True):
        if self._closed:return
        self._closed=True
        for ticket in self._queue:ticket.future.cancel()
        self._executor.shutdown(wait=True,cancel_futures=True)
        self._queue.clear()
        if require_committed:self._observe_previous_commit()

    def __enter__(self):return self
    def __exit__(self,exc_type,exc,tb):
        self.close(require_committed=exc_type is None)
        return False


class PrefetchBatches(OrderedBatchPrefetch):
    """Convenience interface for the audited deterministic EpisodeDataset only.

    PrefetchBatches(dataset,sampler,workers=2,depth=4).next_batch()
    returns (indices,examples). Pass max_batches for the remaining segment's
    microbatch budget. close() never commits and does not hide a training error;
    close(require_committed=True) additionally checks the last consumed batch.
    """
    def __init__(self,dataset,sampler,workers=2,depth=4,*,max_batches=None,deterministic_dataset=True):
        super().__init__(dataset,sampler,workers=workers,prefetch_batches=depth,max_batches=max_batches,
                         deterministic_dataset=deterministic_dataset)

    def close(self,*,require_committed=False):
        return super().close(require_committed=require_committed)
