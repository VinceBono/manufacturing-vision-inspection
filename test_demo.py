from demo import dataset, features


def test_shape():
    x, y = dataset(42, 20)
    assert x.shape == (20, 16, 16)
    assert features(x).shape == (20, 1)
    assert len(y) == 20
