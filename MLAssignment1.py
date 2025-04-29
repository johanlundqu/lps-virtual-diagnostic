# -*- coding: utf-8 -*-
"""
SCHOOL WORK, EDAN96.
"""

import matplotlib.pyplot as plt 
import numpy as np
import umap
from sklearn import datasets, metrics, cluster
from sklearn.model_selection import train_test_split
import sklearn

digits = datasets.load_digits() # Dataset is data [vectors of flat digits], target [the number in each vector], frame [no idea], feature names [names of each element in vector, the pixel names by index], target_names [0-9], images [reshaped vectors 8x8]
# %% UMAP
reducer = umap.UMAP(random_state=42) #This is somehow dim reducing our data to two variables, which we then plot with color according to label
reducer.fit(digits.data)
embedding = reducer.transform(digits.data)

plt.scatter(embedding[:, 0], embedding[:, 1], c=digits.target, cmap='Spectral', s=5)
plt.gca().set_aspect('equal', 'datalim')
plt.colorbar(boundaries=np.arange(11)-0.5).set_ticks(np.arange(10))
plt.title('UMAP projection of the Digits dataset', fontsize=14);
# %% ASSIGNEMT 4
mean_imgs = np.array([digits.data[digits.target==i].mean(axis=0) for i in range(10)])

L2_ALL_IMAGES=[np.linalg.norm(i) for i in digits['images']]
L2=[np.linalg.norm(i) for i in mean_imgs]


# Step 4

def cosi(A,B):
    return np.dot(A,B)/(np.linalg.norm(A)*np.linalg.norm(B))

digi_norm=np.array([i/np.amax(i) for i in digits.data])
mean_norm=np.array([i/np.amax(i) for i in mean_imgs])

co_ma=[]

for j in mean_norm:
    co_ma.append([cosi(j,i) for i in digi_norm])

co_ma=np.asarray(co_ma)

for i in range(0, 10):

    min_idx = np.argmin(co_ma[:,i])
    max_idx = np.argmax(co_ma[:,i])

    fig, axs = plt.subplots(1,3,figsize=(10,10))
    
    # reference image
    axs[0].set_title(f"{i}")        
    axs[0].imshow(mean_imgs[i].reshape(8,8))
    
    # image and data with highest similarity to reference
    axs[1].set_title(f"{max_idx}, sim:{co_ma[max_idx, i]:.3f}, y:{digits.target[max_idx]}")
    axs[1].imshow((digi_norm[max_idx]).reshape(8,8))
    
    # image and data with lowest similarity to reference
    axs[2].set_title(f"{min_idx}, sim:{co_ma[min_idx, i]:.3f}, y:{digits.target[min_idx]}")
    axs[2].imshow((digi_norm[min_idx]).reshape(8,8))

plt.show()
# %% ASSIGNMENT 5 and 6

X,Xtest,Y,Ytest=train_test_split(digi_norm,digits.target[:],test_size=0.30,random_state=1)

k_near=sklearn.neighbors.KNeighborsClassifier(n_neighbors=5,algorithm='brute')

k_near.fit(X,Y)

Ypred=k_near.predict(Xtest)
dist, neigh=k_near.kneighbors(Xtest)

print("Classification report for classifier %s:\n%s\n"
      % (k_near, metrics.classification_report(Ytest, Ypred)))
print("Confusion matrix:\n%s" % metrics.confusion_matrix(Ytest, Ypred))


images_and_predictions = list(zip([np.reshape(i,(8,8)) for i in Xtest], Ypred))
for index, (image, prediction) in enumerate(images_and_predictions[:4]):
    plt.subplot(2, 4, index + 5)
    plt.axis('off')
    plt.imshow(image, cmap=plt.cm.gray_r, interpolation='nearest')
    plt.title('Prediction: %i' % prediction)

plt.show()
# %% ASSIGNMENT 7

k_mean=cluster.KMeans(n_clusters=10)

k_mean.fit(X)
'''
for i in k_mean.cluster_centers_[:]: #Can't find three/8 it seems, some similarity to UMAP choices, but not 1:1
    plt.figure()
    plt.imshow(np.reshape(i,(8,8)))
'''
print('Completeness: '+str(metrics.completeness_score( Y, k_mean.labels_))) #A clustering result satisfies completeness if all the data points that are members of a given class are elements of the same cluster.
print('Homogenity: '+str(metrics.homogeneity_score( Y, k_mean.labels_))) #A clustering result satisfies homogeneity if all of its clusters contain only data points which are members of a single class.

k_near=sklearn.neighbors.KNeighborsClassifier(n_neighbors=5,algorithm='brute')

k_near.fit(X,k_mean.labels_)
Ypred=k_near.predict(Xtest)

print("Classification report for classifier %s:\n%s\n"
      % (k_near, metrics.classification_report(Ytest, Ypred)))
print("Confusion matrix:\n%s" % metrics.confusion_matrix(Ytest, Ypred))

