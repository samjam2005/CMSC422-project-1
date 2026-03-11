from math import *
import random
from numpy import *
import matplotlib.pyplot as plt

import datasets

waitForEnter=False

def generateUniformExample(numDim):
    return [random.random() for d in range(numDim)]

def generateUniformDataset(numDim, numEx):
    return [generateUniformExample(numDim) for n in range(numEx)]

def computeExampleDistance(x1, x2):
    dist = 0.0
    for d in range(len(x1)):
        dist += (x1[d] - x2[d]) * (x1[d] - x2[d])
    return sqrt(dist)

def computeDistances(data):
    N = len(data)
    D = len(data[0])
    dist = []
    for n in range(N):
        for m in range(n):
            dist.append( computeExampleDistance(data[n],data[m])  / sqrt(D))
    return dist

def computeDistancesSubdims(data, d):
    N = len(data)
    D = len(data[0])
    dims = random.permutation(D)[:d]
    dist = []
    for i in range(N):
        for j in range(i):
            x1 = data[i][dims]
            x2 = data[j][dims]
            dist.append(computeExampleDistance(x1, x2) / sqrt(d))
    return dist

N    = 200                   # number of examples
Dims = [2, 8, 32, 128, 512]   # dimensionalities to try
Cols = ['#FF0000', '#880000', '#000000', '#000088', '#0000FF']
Bins = arange(0, 1, 0.02)

plt.xlabel('distance / sqrt(dimensionality)')
plt.ylabel('# of pairs of points at that distance')
plt.title('dimensionality versus uniform point distances')

for i,d in enumerate(Dims):
    distances = computeDistances(generateUniformDataset(d, N))
    print("D=%d, average distance=%g" % (d, mean(distances) * sqrt(d)))
    plt.hist(distances,
             Bins,
             histtype='step',
             color=Cols[i])
    if waitForEnter:
        plt.legend(['%d dims' % d for d in Dims])
        plt.show(False)
        x = input('Press enter to continue...')


plt.legend(['%d dims' % d for d in Dims])
plt.savefig('fig.pdf')
plt.show()

digitData = vstack((datasets.DigitData.X, datasets.DigitData.Xte))
digitData = digitData[:200]   # keep same size as original HighD experiment
plt.figure()
distances784 = computeDistances(digitData)
plt.hist(distances784, Bins, histtype='step', color='black')
plt.xlabel('distance / sqrt(dimensionality)')
plt.ylabel('# of pairs of points at that distance')
plt.title('pairwise digit distances in 784 dimensions')
plt.savefig('digits_784_hist.pdf')
plt.show()

plt.figure()
plt.xlabel('distance / sqrt(dimensionality)')
plt.ylabel('# of pairs of points at that distance')
plt.title('dimensionality versus digit point distances')

for i, d in enumerate(Dims):
    distances = computeDistancesSubdims(digitData, d)
    print("Digit D=%d, average distance=%g" % (d, mean(distances) * sqrt(d)))
    plt.hist(distances, Bins, histtype='step', color=Cols[i])

plt.legend(['%d dims' % d for d in Dims])
plt.savefig('digits_subdims_fig.pdf')
plt.show()
