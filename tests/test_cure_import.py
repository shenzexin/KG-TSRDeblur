from tools.import_cure_annotations import convert


def test_cure_group_and_coordinate_conversion():
    text='1 6 10 80 30 80 10 60 30 60'
    rows=convert(text,'01_04_01_02_03',100,'bottom-left')
    assert len(rows)==300
    assert rows[0]['annotations']==[{'box':[10.,20.,30.,40.],'label':5}]
    assert rows[0]['group_id']=='01_04'
    assert rows[1]['annotations']==[]
    alternative=convert(text,'01_04_01_07_01',100,'bottom-left')
    assert alternative[0]['group_id']==rows[0]['group_id']
