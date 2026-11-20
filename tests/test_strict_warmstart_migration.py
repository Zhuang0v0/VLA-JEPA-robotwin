import json
from pathlib import Path
import tempfile
import unittest
import torch
from torch import nn
from robotwin_adapt.warmstart import strict_model_warmstart
from robotwin_adapt.checkpoint import sha256_file


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Linear(2,2)
        self.action_model=nn.Module()
        self.vj_predictor=nn.Module()
        for name in ('action_encoder','action_decoder','state_encoder'):
            setattr(self.action_model,name,nn.Linear(2,2))
        for name in ('predictor_embed','predictor_proj'):
            setattr(self.vj_predictor,name,nn.Linear(2,2))


class WarmstartTest(unittest.TestCase):
    def test_all_interfaces_loaded_and_lr_partition_retained(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); source=Model(); target=Model()
            checkpoint=root/'step-3000.pt'; original=root/'original.json'
            torch.save(source.state_dict(),checkpoint)
            keys=list(source.state_dict()); loaded=[k for k in keys if k.startswith('body.')]
            original.write_text(json.dumps(dict(loaded=loaded,reset={k:'reset' for k in keys if k not in loaded})))
            report=strict_model_warmstart(target,checkpoint,original,root/'report.json',sha256_file(checkpoint))
            self.assertEqual(report['reset'],{})
            self.assertEqual(set(report['lr_group_loaded']),set(loaded))
            self.assertEqual(report['source_checkpoint_step'],3000)
            for k,v in target.state_dict().items(): self.assertTrue(torch.equal(v,source.state_dict()[k]))

    def test_missing_unexpected_shape_dtype_and_hash_fail_closed(self):
        for mutation in ('missing','unexpected','shape','dtype','hash'):
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as folder:
                root=Path(folder); model=Model(); state=model.state_dict()
                original=root/'original.json'; original.write_text(json.dumps(dict(loaded=list(state),reset={})))
                key=next(iter(state))
                if mutation=='missing': del state[key]
                if mutation=='unexpected': state['unplanned']=torch.zeros(1)
                if mutation=='shape': state[key]=torch.zeros(7)
                if mutation=='dtype': state[key]=state[key].double()
                checkpoint=root/'step-3000.pt'; torch.save(state,checkpoint)
                digest='invalid' if mutation=='hash' else sha256_file(checkpoint)
                with self.assertRaises(ValueError):
                    strict_model_warmstart(model,checkpoint,original,root/'report.json',digest)
                self.assertFalse((root/'report.json').exists())


if __name__=='__main__': unittest.main()
