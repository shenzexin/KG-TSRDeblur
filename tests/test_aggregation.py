import pytest
from tools.aggregate_runs import aggregate


def test_equal_dataset_weight_and_sample_std():
    rows = [dict(seed=s,dataset=d,values={'top1':v}) for s,d,v in
            [(42,'a',.2),(42,'b',.8),(43,'a',.4),(43,'b',1.)]]
    result = aggregate(rows,[42,43],['a','b'])['top1']
    assert result['mean'] == pytest.approx(.6)
    assert result['sample_std'] == pytest.approx(2**.5*.1)
    with pytest.raises(ValueError):
        aggregate(rows[:-1],[42,43],['a','b'])
    with pytest.raises(ValueError):
        aggregate(rows+[rows[0]],[42,43],['a','b'])
