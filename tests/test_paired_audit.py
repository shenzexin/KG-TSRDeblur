from tools.paired_audit import cluster_intervals


def test_constant_source_effect_and_variable_group_sizes():
    result=cluster_intervals({'a':[1,1,2.], 'b':[3,3,6.]},repeats=100)
    assert result['top1_fraction']['delta']==1
    assert result['top1_fraction']['percentile_95_ci']==[1,1]
    assert result['psnr_db']['delta']==2
    assert result['psnr_db']['percentile_95_ci']==[2,2]
