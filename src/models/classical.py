import numpy as np
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.linear_model import LogisticRegression

def pixel_features(images):
    """Convert raw NHWC to float features"""
    features = images.reshape(len(images), -1).astype(np.float32)
    features /= 255.0
    return features

def as_batch_classifier(estimator):
    def predict(batch):
        features = batch.reshape(len(batch), -1).cpu().numpy()
        return estimator.predict(features)
    return predict

class _ClassicalClassifier:
    def __init__(self, estimator):
        self.estimator = estimator
        self._predict_batch = as_batch_classifier(estimator)

    def fit(self, images, labels):
        self.estimator.fit(pixel_features(images), labels)
        return self

    def predict(self, images):
        return self.estimator.predict(pixel_features(images))

    def __call__(self, batch):
        return self._predict_batch(batch)


class KNNClassifier(_ClassicalClassifier):
    def __init__(self, k=5):
        super().__init__(KNeighborsClassifier(n_neighbors=k))


class NearestCentroidClassifier(_ClassicalClassifier):
    def __init__(self):
        super().__init__(NearestCentroid())
    
    def centroids(self):
        return self.estimator.centroids_

class LogisticRegressionClassifier(_ClassicalClassifier):
    def __init__(self):
        super().__init__(LogisticRegression)