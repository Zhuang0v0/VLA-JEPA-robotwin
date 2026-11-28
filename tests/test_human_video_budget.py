"""Video-only resize budgets bind native worker and inference inputs."""
import copy
from functools import partial
import math
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from robotwin_adapt.human_inputs import (process_human_inputs, resolve_video_resize_budget,
    video_grid_pixel_budget, video_pixel_limits)
from robotwin_adapt.qwen_inputs import (action_prompt_values, build_qwenvl_inputs_cpu,
    input_binding, validate_prebuilt_human_inputs)
from tests.test_human_inputs import FakeBatch, FakeProcessor, demo
from tests.test_qwen_prebuilt import config

MIN_PIXELS=4096
QUARTER_PIXELS=6291456


class BudgetProcessor(FakeProcessor):
    def __init__(self):
        super().__init__()
        self.video_processor=SimpleNamespace(temporal_patch_size=2,merge_size=2,patch_size=16,
            size={'shortest_edge':131072,'longest_edge':25165824})
        self.image_processor=SimpleNamespace(size={'shortest_edge':65536,'longest_edge':16777216})
    def __call__(self,**kwargs):
        effective=dict(kwargs)
        if 'videos_kwargs' in kwargs:
            # Catch the real HF 4.57 failure, rather than a fake that quietly
            # accepts missing metadata/sampling flags from flat kwargs.
            assert set(kwargs['videos_kwargs'])=={'size','video_metadata','do_sample_frames'}
            assert kwargs['videos_kwargs']['do_sample_frames'] is False
            assert kwargs['text_kwargs']=={'padding':True,'truncation':False}
            assert kwargs['common_kwargs']=={'return_tensors':'pt'}
            assert not set(kwargs)&{'size','video_metadata','do_sample_frames','padding','truncation','return_tensors'}
            effective.update(kwargs['videos_kwargs'])
            effective.update(kwargs['text_kwargs'])
            effective.update(kwargs['common_kwargs'])
        data=super().__call__(**effective)
        self.processing_kwargs=kwargs
        size=kwargs.get('videos_kwargs',{}).get('size',self.video_processor.size)
        h,w=(16,24) if size['longest_edge']==QUARTER_PIXELS else (32,48)
        grids=[];ids=[]
        for video in kwargs['videos']:
            grid=[math.ceil(len(video)/2),h,w];grids.append(grid)
            ids.append([9]+[self.video_token_id]*(math.prod(grid)//4)+[self.image_token_id]*3+[987])
        data['video_grid_thw']=np.array(grids,dtype=np.int64)
        data['pixel_values_videos']=np.zeros((sum(math.prod(grid) for grid in grids),1))
        length=max(map(len,ids));data['input_ids']=np.zeros((len(ids),length),dtype=np.int64)
        data['attention_mask']=np.zeros_like(data['input_ids'])
        for i,row in enumerate(ids):
            data['input_ids'][i,-len(row):]=row;data['attention_mask'][i,-len(row):]=1
        return data


def prepared(*,quarter,processor=None):
    processor=processor or BudgetProcessor()
    item=demo(61,sampling_version='rgb-12hz')
    images=[[np.zeros((224,224,3),np.uint8)]*3]
    cfg=config()
    if quarter:
        cfg.framework.human_condition.update(video_min_pixels=MIN_PIXELS,video_max_pixels=QUARTER_PIXELS)
    values=action_prompt_values(cfg)
    with patch('robotwin_adapt.human_inputs.process_human_inputs',
            side_effect=partial(process_human_inputs,metadata_factory=SimpleNamespace)):
        inputs,audit=build_qwenvl_inputs_cpu(processor,cfg,images,['Move'],human_demos=[item],
            prompt_replace_dict=values,prompt_template=cfg.datasets.vla_data.CoT_prompt)
    compact={key:value for key,value in item.items() if key not in ('frames','timestamps','frame_indices')}
    compact.update(preprocessed=True,sampled_frames=len(item['frames']))
    return inputs,audit,[dict(image=images[0],lang='Move',human_demo=compact)],values,cfg,processor


def validate(inputs,audit,examples,values,cfg,processor):
    return validate_prebuilt_human_inputs(inputs,audit,examples,prompt_replace_dict=values,
        prompt_template=cfg.datasets.vla_data.CoT_prompt,
        video_min_pixels=cfg.framework.human_condition.get('video_min_pixels'),
        video_max_pixels=cfg.framework.human_condition.get('video_max_pixels'),
        video_processor=processor.video_processor)


class HumanVideoBudgetTests(unittest.TestCase):
    def test_budget_is_video_only_and_keeps_all_frames_and_timestamps(self):
        processor=BudgetProcessor();original_image=copy.deepcopy(processor.image_processor.size)
        original_video=copy.deepcopy(processor.video_processor.size)
        old,old_audit,*_=prepared(quarter=False,processor=processor)
        self.assertNotIn('videos_kwargs',processor.processing_kwargs)
        inputs,audit,examples,values,cfg,_=prepared(quarter=True,processor=processor)
        video_kwargs=processor.processing_kwargs['videos_kwargs']
        self.assertEqual(video_kwargs['size'],{
            'shortest_edge':MIN_PIXELS,'longest_edge':QUARTER_PIXELS})
        self.assertIs(video_kwargs['do_sample_frames'],False)
        self.assertEqual(len(video_kwargs['video_metadata']),1)
        self.assertEqual(video_kwargs['video_metadata'][0].fps,30)
        self.assertEqual(video_kwargs['video_metadata'][0].frames_indices[-1],150)
        self.assertNotIn('size',processor.processing_kwargs)
        self.assertNotIn('images_kwargs',processor.processing_kwargs)
        self.assertEqual(processor.processing_kwargs['text_kwargs'],{'padding':True,'truncation':False})
        self.assertEqual(processor.processing_kwargs['common_kwargs'],{'return_tensors':'pt'})
        self.assertEqual(processor.image_processor.size,original_image)
        self.assertEqual(processor.video_processor.size,original_video)
        np.testing.assert_array_equal(inputs['image_grid_thw'],old['image_grid_thw'])
        np.testing.assert_array_equal(inputs['pixel_values'],old['pixel_values'])
        for field in ('frame_indices','timestamps','qwen_time_token_seconds','sampled_frames','processor_frames'):
            self.assertEqual(audit['examples'][0][field],old_audit['examples'][0][field])
        self.assertEqual(audit['video_max_pixels'],QUARTER_PIXELS)
        self.assertEqual(audit['video_min_pixels'],MIN_PIXELS)
        self.assertEqual(audit['examples'][0]['video_grid_thw'],[31,16,24])
        self.assertEqual(audit['examples'][0]['video_visual_tokens'],old_audit['examples'][0]['video_visual_tokens']//4)
        self.assertIs(validate(inputs,audit,examples,values,cfg,processor),inputs)

    def test_large_old_inputs_cannot_impersonate_a_quarter_budget(self):
        inputs,audit,examples,values,cfg,processor=prepared(quarter=False)
        cfg.framework.human_condition.update(video_min_pixels=MIN_PIXELS,video_max_pixels=QUARTER_PIXELS)
        with self.assertRaisesRegex(ValueError,'budget'):
            validate(inputs,audit,examples,values,cfg,processor)
        # Even editing the declared policy and binding cannot make a 12k grid
        # fit the actual requested cap: inspect the real tensor grid as well.
        forged=copy.deepcopy(audit)
        forged['video_resize_budget']=resolve_video_resize_budget(processor.video_processor,
            video_min_pixels=MIN_PIXELS,video_max_pixels=QUARTER_PIXELS)
        forged.update(video_min_pixels=MIN_PIXELS,video_max_pixels=QUARTER_PIXELS)
        forged['input_binding']=input_binding([x['image'] for x in examples],[x['lang'] for x in examples],
            [x['human_demo'] for x in examples],prompt_replace_dict=values,
            prompt_template=cfg.datasets.vla_data.CoT_prompt,video_resize_budget=forged['video_resize_budget'])
        with self.assertRaisesRegex(ValueError,'video_max_pixels'):
            validate(inputs,forged,examples,values,cfg,processor)

    def test_binding_and_grid_cannot_be_reused_under_a_different_budget(self):
        inputs,audit,examples,values,cfg,processor=prepared(quarter=True)
        changed=copy.deepcopy(audit);changed['video_resize_budget']['min_pixels']+=1
        with self.assertRaisesRegex(ValueError,'budget'):
            validate(inputs,changed,examples,values,cfg,processor)
        changed=copy.deepcopy(audit);changed['examples'][0]['video_grid_thw']=[31,32,48]
        with self.assertRaisesRegex(ValueError,'grid'):
            validate(inputs,changed,examples,values,cfg,processor)

    def test_unconfigured_legacy_prebuilt_and_robot_only_paths_keep_behavior(self):
        inputs,audit,examples,values,cfg,processor=prepared(quarter=False)
        legacy=copy.deepcopy(audit)
        for key in ('video_resize_budget','video_max_pixels','video_min_pixels'):legacy.pop(key)
        legacy['input_binding']=input_binding([x['image'] for x in examples],[x['lang'] for x in examples],
            [x['human_demo'] for x in examples],prompt_replace_dict=values,
            prompt_template=cfg.datasets.vla_data.CoT_prompt)
        self.assertIs(validate(inputs,legacy,examples,values,cfg,processor),inputs)
        cfg.framework.human_condition.update(video_min_pixels=MIN_PIXELS,video_max_pixels=QUARTER_PIXELS)
        batch,plain_audit=build_qwenvl_inputs_cpu(processor,cfg,[examples[0]['image']],['Move'])
        self.assertIsNone(plain_audit)
        self.assertEqual(processor.template_kwargs['tokenize'],True)

    def test_odd_temporal_padding_is_not_rejected_as_a_hard_total_pixel_cap(self):
        budget=dict(mode='explicit',patch_size=16,merge_size=2,temporal_patch_size=2,
            min_pixels=4096,max_pixels=60*256*384)
        checked=video_grid_pixel_budget([31,16,24],61,budget)
        self.assertEqual(checked['budget_reference_pixels'],budget['max_pixels'])
        self.assertGreater(checked['video_pixel_volume'],budget['max_pixels'])

    def test_invalid_or_partial_explicit_pixel_limits_fail(self):
        self.assertIsNone(video_pixel_limits())
        for low,high in ((None,QUARTER_PIXELS),(MIN_PIXELS,None),(True,QUARTER_PIXELS),
                         (0,QUARTER_PIXELS),(MIN_PIXELS,1.0),(QUARTER_PIXELS,MIN_PIXELS)):
            with self.subTest(low=low,high=high),self.assertRaises(ValueError):video_pixel_limits(low,high)


@unittest.skipUnless(os.environ.get('VLAJEPA_QWEN_PROCESSOR_PATH'),'Local native Qwen processor required')
class NativeHumanVideoBudgetTests(unittest.TestCase):
    def test_native_quarter_budget_keeps_robot_pixels_and_temporal_coverage(self):
        import torch
        from transformers import AutoProcessor
        processor=AutoProcessor.from_pretrained(os.environ['VLAJEPA_QWEN_PROCESSOR_PATH'],local_files_only=True)
        item=demo(61,frames=np.zeros((61,512,768,3),np.uint8),sampling_version='rgb-12hz')
        images=[[np.zeros((224,224,3),np.uint8)]*3]
        cfg=config();values=action_prompt_values(cfg)
        original_image=copy.deepcopy(processor.image_processor.size)
        original_video=copy.deepcopy(processor.video_processor.size)
        common=dict(images=images,instructions=['Move'],human_demos=[item],prompt_replace_dict=values,
                    prompt_template=cfg.datasets.vla_data.CoT_prompt)
        old,old_audit=build_qwenvl_inputs_cpu(processor,cfg,**common)
        cfg.framework.human_condition.update(video_min_pixels=MIN_PIXELS,video_max_pixels=QUARTER_PIXELS)
        new,new_audit=build_qwenvl_inputs_cpu(processor,cfg,**common)
        for key in ('input_ids','attention_mask','image_grid_thw','pixel_values','video_grid_thw','pixel_values_videos'):
            self.assertIsInstance(new[key],torch.Tensor,key)
        self.assertTrue(torch.equal(old['image_grid_thw'],new['image_grid_thw']))
        self.assertTrue(torch.equal(old['pixel_values'],new['pixel_values']))
        self.assertEqual(processor.image_processor.size,original_image)
        self.assertEqual(processor.video_processor.size,original_video)
        for field in ('frame_indices','timestamps','qwen_time_token_seconds','sampled_frames','processor_frames'):
            self.assertEqual(old_audit['examples'][0][field],new_audit['examples'][0][field])
        self.assertLess(new_audit['total_video_visual_tokens'],old_audit['total_video_visual_tokens']*.34)
        compact={key:value for key,value in item.items() if key not in ('frames','timestamps','frame_indices')}
        compact.update(preprocessed=True,sampled_frames=61)
        self.assertIs(validate(new,new_audit,[dict(image=images[0],lang='Move',human_demo=compact)],
                               values,cfg,processor),new)

    def test_structured_video_text_common_kwargs_keep_padding_and_torch_output(self):
        import torch
        from transformers import AutoProcessor
        processor=AutoProcessor.from_pretrained(os.environ['VLAJEPA_QWEN_PROCESSOR_PATH'],local_files_only=True)
        cfg=config();cfg.framework.human_condition.update(video_min_pixels=MIN_PIXELS,video_max_pixels=QUARTER_PIXELS)
        items=[demo(5),demo(7)]
        images=[[np.zeros((224,224,3),np.uint8)]*3 for _ in items]
        inputs,audit=build_qwenvl_inputs_cpu(processor,cfg,images,['Move','Move the shown object carefully.'],
            human_demos=items,prompt_replace_dict=action_prompt_values(cfg),
            prompt_template=cfg.datasets.vla_data.CoT_prompt)
        for key,value in inputs.items():
            self.assertIsInstance(value,torch.Tensor,key)
        self.assertEqual(tuple(inputs['input_ids'].shape),tuple(inputs['attention_mask'].shape))
        self.assertEqual(inputs['input_ids'].shape[0],2)
        self.assertLess(inputs['attention_mask'][0].sum(),inputs['attention_mask'][1].sum())
        self.assertEqual([row['sampled_frames'] for row in audit['examples']],[5,7])
        self.assertEqual([row['processor_frames'] for row in audit['examples']],[6,8])
        for source,row in zip(items,audit['examples']):
            self.assertEqual(row['source_fps'],30)
            self.assertEqual(row['frame_indices'],source['frame_indices'].tolist())
            np.testing.assert_array_equal(row['timestamps'],source['timestamps'])


if __name__=='__main__':unittest.main()
