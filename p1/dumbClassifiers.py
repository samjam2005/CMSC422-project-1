"""
In dumbClassifiers.py, we implement the world's simplest classifiers:
  1) Always predict +1
  2) Always predict the most frequent label from the training data
  3) Just use the sign of the first feature to decide on label
"""

from binary import *
from numpy  import *

import util

class AlwaysPredictOne(BinaryClassifier):
    """
    This defines the classifier that always predicts +1.
    """

    def __init__(self, opts):
        """
        do nothing
        """
        pass

    def online(self):
        return False

    def __repr__(self):
        return "AlwaysPredictOne"

    def predict(self, X):
        return 1

    def train(self, X, Y):
        pass


class AlwaysPredictMostFrequent(BinaryClassifier):
    """
    This defines the classifier that always predicts the
    most frequent label from the training data.
    """

    def __init__(self, opts):
        """
        if we haven't been trained, assume most frequent class is +1
        """
        self.mostFrequentClass = 1

    def online(self):
        return False

    def __repr__(self):
        return "AlwaysPredictMostFrequent(%d)" % self.mostFrequentClass

    def predict(self, X):
        return self.mostFrequentClass

    def train(self, X, Y):
        pos = sum(Y >= 0)
        neg = sum(Y < 0)

        if pos >= neg:
            self.mostFrequentClass = 1
        else:
            self.mostFrequentClass = -1


class FirstFeatureClassifier(BinaryClassifier):
    """
    This defines the classifier that always predicts on the basis of
    the first feature only.  In particular, we maintain two
    predictors: one for when the first feature is >0, one for when the
    first feature is <= 0.
    """

    def __init__(self, opts):
        """
        if we haven't been trained, always return 1
        """
        self.classForPos = 1
        self.classForNeg = 1

    def online(self):
        return False

    def __repr__(self):
        return "FirstFeatureClassifier(%d,%d)" % (self.classForPos, self.classForNeg)

    def predict(self, X):
        if X[0] > 0:
            return self.classForPos
        else:
            return self.classForNeg

    def train(self, X, Y):
        pos_ids = X[:, 0] > 0
        neg_ids = X[:, 0] <= 0

        if sum(pos_ids) > 0:
            self.classForPos = util.mode(Y[pos_ids])

        if sum(neg_ids) > 0:
            self.classForNeg = util.mode(Y[neg_ids])