from dataclasses import asdict
import torch
from kg_tsrdeblur.model import KGTSRDeblur, ModelConfig
from kg_tsrdeblur.utils import load_restorer


def test_static_weight_policy_survives_loading(tmp_path):
    config=ModelConfig(width=8,transformer_blocks=2,refinement_channels=4)
    model=KGTSRDeblur(config)
    path=tmp_path/'static.pt'
    torch.save(dict(kind='restorer',model_config=asdict(config),model=model.state_dict(),
                    inference_policy={'zero_reliability':True}),path)
    restored,_=load_restorer(path)
    restored.eval()
    x=torch.rand(1,3,32,32)
    with torch.no_grad():
        first,gate=restored(x,torch.randn(1,16),torch.ones(1),True)
        second=restored(x,torch.zeros(1,16),torch.zeros(1))
    assert torch.equal(first,second)
    assert torch.count_nonzero(gate)==0
