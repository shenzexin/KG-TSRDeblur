import pytest
from tools.select_validation_candidate import choose


def test_selection_priority_and_tie_breaks():
    candidates=[dict(step=0,top1=.9,psnr=32),dict(step=250,top1=.91,psnr=31),
                dict(step=500,top1=.91,psnr=31)]
    assert choose(candidates)['step']==250
    with pytest.raises(ValueError):
        choose([dict(step=0,top1=float('nan'),psnr=32)])
