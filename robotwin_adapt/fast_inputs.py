"""Legacy background Qwen preprocessing without a video pipeline."""
from concurrent.futures import ThreadPoolExecutor
import copy
from starVLA.model.framework.vla_only import action_positions


class BatchPreparation:
    def __init__(self, model):
        self.text = copy.deepcopy(model.qwen_vl_interface.processor)
        self.template = model.config.datasets.vla_data.CoT_prompt
        self.tokens = (model.replace_prompt, model.embodied_replace_prompt)
        self.token_id = model.embodied_action_token_id
        self.count = model.query_count

    def prepare(self, examples):
        messages = []
        for ex in examples:
            prompt = (self.template.replace('{instruction}', ex['lang'])
                      .replace('{actions}', self.tokens[0]).replace('{e_actions}', self.tokens[1]))
            content = [{'type': 'image', 'image': image} for image in ex['image']]
            content.append({'type': 'text', 'text': prompt})
            messages.append([{'role': 'user', 'content': content}])
        inputs = self.text.apply_chat_template(messages, tokenize=True, padding=True,
                                               add_generation_prompt=True, return_dict=True,
                                               return_tensors='pt')
        positions = action_positions(inputs['input_ids'], self.token_id, self.count)
        return examples, {k: v.pin_memory() for k, v in inputs.items()}, tuple(
            v.pin_memory() for v in positions)

    def batches(self, loader, device):
        with ThreadPoolExecutor(1) as worker:
            batches = iter(loader)
            raw = next(batches, None)
            pending = worker.submit(self.prepare, raw) if raw is not None else None
            while pending is not None:
                examples, inputs, positions = pending.result()
                raw = next(batches, None)
                pending = worker.submit(self.prepare, raw) if raw is not None else None
                yield examples, dict(
                    prepared_qwen={k: v.to(device, non_blocking=True) for k, v in inputs.items()},
                    prepared_positions=tuple(v.to(device, non_blocking=True) for v in positions))
