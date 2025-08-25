from torchtext.datasets import AG_NEWS # type: ignore

# Return lists: X (texts), y (0..3)
def load_ag_news(train_n=None, test_n=None):
    train = list(AG_NEWS(split='train'))
    test = list(AG_NEWS(split='test'))
    if train_n: train = train[:train_n]
    if test_n: test = test[:test_n]
    y_train = [y-1 for y,_ in train]
    X_train = [x for _,x in train]
    y_test = [y-1 for y,_ in test]
    X_test = [x for _,x in test]
    return X_train, y_train, X_test, y_test