"""CPU worker transport: preserve inputs/labels, do not send decoded human RGB."""
import copy
import importlib.util
import os
import pickle
from pathlib import Path
import tempfile
import unittest

import numpy as np
from robotwin_adapt.human_prefetch import (HumanPrefetchCollator, PREFETCH_SCHEMA,
                                          compact_demo, unpack_prefetched_batch)
from robotwin_adapt.human_train import compact_human_input_audit

try:
    import torch
except ImportError:
    torch = None


def config():
    return dict(framework=dict(qwenvl=dict(base_vlm='fake-local-processor'),
        action_model=dict(action_horizon=50), vj2_model=dict(num_frames=8, action_token_bank_size=28,
            special_action_token='<|action_{}|>', num_action_tokens_per_timestep=8,
            embodied_action_token='<|embodied_action|>', num_embodied_action_tokens_per_instruction=32)),
        datasets=dict(vla_data=dict(CoT_prompt='Task {instruction}. Frames {actions}; policy {e_actions}.')))


def example(index=0):
    demo = dict(frames=np.full((4, 64, 64, 3), index, np.uint8),
        frame_indices=np.array([0, 2, 5, 7]), timestamps=np.array([0, 2, 5, 7])/30,
        source_fps=30., sampling_fps=12., source_frame_count=8,
        sampling_version='human_rgb_nearest_pts_12hz_terminal_v1',
        human_id=f'human-{index}', video_path=f'/example/{index}.mp4')
    return dict(image=[np.full((32,32,3),index,np.uint8) for _ in range(3)],
        video=np.full((3,8,32,32,3),index,np.uint8),lang=f'task {index}',
        action=np.full((50,16),index,np.float32),state=np.full((1,16),index,np.float32),
        human_demo=demo,human_id=demo['human_id'],human_timestamps=demo['timestamps'],
        action_padding_mask=np.zeros(50,bool),video_padding_mask=np.zeros(8,bool))


class FakeTokenizer:
    def __init__(self):
        self.vocab={'base': 0}
    def get_vocab(self):
        return dict(self.vocab)
    def add_tokens(self,tokens,special_tokens=True):
        assert special_tokens
        for token in tokens:
            self.vocab[token]=len(self.vocab)
        return len(tokens)
    def convert_tokens_to_ids(self,token):
        return self.vocab[token]


class FakeProcessor:
    def __init__(self,path):
        self.path=path
        self.tokenizer=FakeTokenizer()


def processor_factory(path):
    return FakeProcessor(path)


def fake_builder(processor,cfg,images,instructions,*,prompt_replace_dict,prompt_template,human_demos):
    """Keep test work CPU-only; native math is tested by test_qwen_inputs."""
    assert processor.tokenizer.padding_side=='left'
    assert prompt_replace_dict['{actions}'].count('<|action_')==24
    assert prompt_replace_dict['{e_actions}'].count('<|embodied_action|>')==32
    assert prompt_template==cfg['datasets']['vla_data']['CoT_prompt']
    assert all('frames' in demo and 'timestamps' in demo for demo in human_demos)
    values=[int(views[0][0,0,0]) for views in images]
    audits=[]
    for value,demo,instruction in zip(values,human_demos,instructions):
        assert instruction==f'task {value}' and np.all(demo['frames']==value)
        audits.append(dict(human_id=demo['human_id'],source_fps=demo['source_fps'],
            sampling_fps=demo['sampling_fps'],source_frame_count=demo['source_frame_count'],
            sampled_frames=len(demo['frames']),processor_frames=4,temporal_padding_frames=0,
            input_tokens=3,video_visual_tokens=1,robot_image_visual_tokens=3))
    return dict(input_ids=torch.tensor([[value,1,2] for value in values]),
                test_threads=torch.tensor(torch.get_num_threads())),dict(schema_version=1,
        max_input_tokens=32768,padded_input_tokens=3,examples=audits)


class TinyDataset:
    def __len__(self): return 8
    def __getitem__(self,index): return example(index)


class HumanPrefetchEnvelopeTests(unittest.TestCase):
    def test_compact_metadata_drops_full_arrays_without_mutating_demo(self):
        source=example()['human_demo']
        result=compact_demo(source)
        self.assertEqual(result['sampled_frames'],4)
        self.assertTrue(result['preprocessed'])
        self.assertNotIn('frames',result)
        self.assertNotIn('timestamps',result)
        self.assertNotIn('frame_indices',result)
        self.assertTrue(all(not isinstance(value,np.ndarray) for value in result.values()))
        self.assertEqual(source['frames'].shape,(4,64,64,3))

    def test_transport_rejects_unprocessed_or_missing_batch(self):
        for batch in ({},dict(schema=PREFETCH_SCHEMA,examples=[]),
                      dict(schema=PREFETCH_SCHEMA,examples=[example()],prebuilt_qwen_inputs={'input_ids':[[1]]},
                           human_input_audit={'examples':[{}]})):
            with self.subTest(batch_keys=tuple(batch)),self.assertRaises(ValueError):
                unpack_prefetched_batch(batch)
        with self.assertRaises(ValueError): HumanPrefetchCollator(config(),worker_threads=0)


@unittest.skipUnless(torch is not None,'CPU PyTorch required for multiprocessing tensor transport')
class HumanPrefetchTorchTests(unittest.TestCase):
    def collator(self):
        return HumanPrefetchCollator(config(),processor_factory=processor_factory,input_builder=fake_builder)

    def test_processor_consumes_raw_demo_but_queue_contains_only_compact_metadata(self):
        source=[example(1),example(2)]
        collator=self.collator()
        batch=collator(source)
        selected,kwargs=unpack_prefetched_batch(batch)
        self.assertEqual(set(kwargs),{'prebuilt_qwen_inputs','human_input_audit'})
        self.assertEqual(kwargs['prebuilt_qwen_inputs']['input_ids'].tolist(),[[1,1,2],[2,1,2]])
        self.assertEqual(kwargs['prebuilt_qwen_inputs']['input_ids'].device.type,'cpu')
        self.assertFalse(kwargs['prebuilt_qwen_inputs']['input_ids'].is_inference())
        for original,prepared in zip(source,selected):
            for key in ('image','video','action','state','lang','action_padding_mask','video_padding_mask'):
                self.assertIs(original[key],prepared[key])
            self.assertNotIn('frames',prepared['human_demo'])
            self.assertNotIn('human_timestamps',prepared)
            self.assertIn('frames',original['human_demo'])
        compact=compact_human_input_audit(batch['human_input_audit'],selected)
        self.assertEqual([row['human_id'] for row in compact['examples']],['human-1','human-2'])
        token_ids=batch['human_input_audit']['worker_special_token_ids']
        self.assertEqual(token_ids,{'action':list(range(1,29)),'embodied':29})
        # Tokenizer is process-local and initialized once; repeat does not append tokens.
        second=collator(source)
        self.assertEqual(second['human_input_audit']['worker_special_token_ids'],token_ids)
        round_trip=pickle.loads(pickle.dumps(collator))
        self.assertIsNone(round_trip._processor)
        self.assertEqual(round_trip(source)['prebuilt_qwen_inputs']['input_ids'].tolist(),[[1,1,2],[2,1,2]])

    def test_two_spawn_workers_preserve_order_cpu_tensors_and_labels(self):
        loader=torch.utils.data.DataLoader(TinyDataset(),batch_size=1,num_workers=2,
            multiprocessing_context='spawn',persistent_workers=True,prefetch_factor=1,
            collate_fn=self.collator())
        iterator=iter(loader)
        try:
            batches=list(iterator)
        finally:
            iterator._shutdown_workers()
        self.assertEqual([batch['prebuilt_qwen_inputs']['input_ids'][0,0].item() for batch in batches],list(range(8)))
        self.assertEqual(len({batch['worker_pid'] for batch in batches}),2)
        self.assertNotIn(os.getpid(),{batch['worker_pid'] for batch in batches})
        for index,batch in enumerate(batches):
            prepared,_=unpack_prefetched_batch(batch)
            self.assertEqual(batch['prebuilt_qwen_inputs']['test_threads'].item(),1)
            self.assertEqual(batch['prebuilt_qwen_inputs']['input_ids'].device.type,'cpu')
            self.assertTrue(np.all(prepared[0]['action']==index))
            self.assertNotIn('frames',prepared[0]['human_demo'])
            compact_human_input_audit(batch['human_input_audit'],prepared)


if __name__=='__main__': unittest.main()
