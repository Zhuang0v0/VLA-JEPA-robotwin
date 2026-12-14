from concurrent.futures import ThreadPoolExecutor
import copy
import torch

from branch_snapshot.frozen_world_graph import FrozenWorldGraph
from branch_snapshot.variants import install

def setup(model, dataset, batch, device):
    install(model,'combined')
    world=model.config.framework.vj2_model
    raw=dataset[0]['video']
    views,frames=raw.shape[:2]
    assert views==world.num_views and frames==world.num_frames and world.context_mode=='legacy'
    encoder=model.vj_encoder.to(device).eval()
    shape=model.vj_processor(videos=raw[0].transpose(0,3,1,2),return_tensors='pt')['pixel_values_videos'].shape[1:]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        pixels=torch.zeros((batch*views,*shape),device=device)
        encoder._robotwin_frozen_world_graph=FrozenWorldGraph(encoder,pixels,batch=batch,views=views,context_mode=world.context_mode)
    torch.cuda.synchronize(device)
    return BatchPreparation(model)

class BatchPreparation:
    def __init__(self,model):
        self.video=copy.deepcopy(model.vj_processor)
        self.text=copy.deepcopy(model.qwen_vl_interface.processor)
        self.template=model.config.datasets.vla_data.get('CoT_prompt','')
        self.tokens=(model.replace_prompt,model.embodied_replace_prompt)
        self.ids=[torch.tensor(model.action_token_ids),torch.tensor([model.embodied_action_token_id])]

    def prepare(self,examples):
        clips=[]
        messages=[]
        for ex in examples:
            clips.extend(v.transpose(0,3,1,2) for v in ex['video'])
            prompt=self.template.replace('{instruction}',ex['lang']).replace('{actions}',self.tokens[0]).replace('{e_actions}',self.tokens[1])
            content=[{'type':'image','image':image} for image in ex['image']]
            content.append({'type':'text','text':prompt})
            messages.append([{'role':'user','content':content}])
        pixels=torch.cat([self.video(videos=clips[i:i+4],return_tensors='pt')['pixel_values_videos'] for i in range(0,len(clips),4)]).pin_memory()
        inputs=self.text.apply_chat_template(messages,tokenize=True,padding=True,add_generation_prompt=True,return_dict=True,return_tensors='pt')
        positions=tuple(torch.isin(inputs['input_ids'],ids).nonzero(as_tuple=True) for ids in self.ids)
        return (examples,pixels,{k:v.pin_memory() for k,v in inputs.items()},tuple(tuple(v.pin_memory() for v in pair) for pair in positions))

    def batches(self,loader,device):
        with ThreadPoolExecutor(1) as worker:
            batches=iter(loader)
            raw=next(batches,None)
            pending=worker.submit(self.prepare,raw) if raw is not None else None
            while pending is not None:
                examples,pixels,inputs,positions=pending.result()
                raw=next(batches,None)
                pending=worker.submit(self.prepare,raw) if raw is not None else None
                yield examples,dict(prepared_world_pixels=pixels.to(device,non_blocking=True),
                    prepared_qwen={k:v.to(device,non_blocking=True) for k,v in inputs.items()},
                    prepared_positions=tuple(tuple(v.to(device,non_blocking=True) for v in pair) for pair in positions))
