# -*- coding: utf-8 -*-
"""CUSTOMER_SEGMENTATION_USING_K_MEAN.ipynb
"""

#IMPORTING DEPENDENCIES
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

"""#DATA COLLECTION AND ANALYSIS"""

#loading the data from csv file  to pandas dataframe
customer_data=pd.read_csv("/content/Mall_Customers.csv")

#first5 rows of the data set
customer_data.head()
#getting the info about the data
customer_data.info()
#checking the null values
customer_data.isnull().sum()

"""chooosing th eannual income coloun and spend coloumn"""

X=customer_data.iloc[ :,[3,4]].values
print(X)

"""WCSS->Within Clusters Sum of Squares"""

# Findiing WCSS value for clusters
wcss=[]
for i in range(1,11):
  kmeans=KMeans(n_clusters=i,init='k-means++',random_state=42)
  kmeans.fit(X)
  wcss.append(kmeans.inertia_)

#polt an elbow graph
sns.set()
plt.plot(range(1,11),wcss)
plt.title('The Elbow Point Graph')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.show()

"""#What do we learn from this graph ?

From the elbow graph, we look for the 'elbow point' where the rate of decrease in WCSS (Within-Cluster Sum of Squares) sharply changes. This point indicates the optimal number of clusters. In this graph, it appears that the elbow is around 3 to 5 clusters, as the decrease in WCSS becomes less significant after that point. Typically, it's chosen at 5 in this case.

Trainning the k mean clustring algo
"""

kmeans=KMeans(n_clusters=5,init='k-means++',random_state=42)
# Predict the cluster for each data point
y_kmeans=kmeans.fit_predict(X)
print(y_kmeans)

"""visualizing all the clusters"""

#plotting all the clusters and their center point
plt.figure(figsize=(8,8))
plt.scatter(X[y_kmeans==0,0],X[y_kmeans==0,1],s=50,c='green',label='Cluster 1')
plt.scatter(X[y_kmeans==1,0],X[y_kmeans==1,1] ,s=50,c='red',label="Cluster 2")
plt.scatter(X[y_kmeans==2,0],X[y_kmeans==2,1] ,s=50,c='yellow',label="Cluster 3")
plt.scatter(X[y_kmeans==3,0],X[y_kmeans==3,1] ,s=50,c='blue',label="Cluster 4")
plt.scatter(X[y_kmeans==4,0],X[y_kmeans==4,1] ,s=50,c='purple',label="Cluster 5")

#plot the centeroid
plt.scatter(kmeans.cluster_centers_[:,0],kmeans.cluster_centers_[:,1],s=100,c='black',label='Centroid')



plt.title('Cluster of Customers')
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.show()

"""#what does the plt.scatter(X[Y.labels_==1,0],X[y.lables==1,1] ,s=50,c='red',lable="Cluster 2") means?

plt.scatter(...): This is the function from Matplotlib used to create a scatter plot.
X[Y.labels_==1,0]: This selects all data points from your X array where the KMeans model (Y) assigned them to Cluster 2 (since labels_==1). The ,0 then specifies that we want the first feature (column) of these points for the x-axis.
X[Y.labels_==1,1]: Similarly, this selects all data points assigned to Cluster 2 and takes their second feature (column) for the y-axis.
s=50: This sets the size of the markers (dots) in the scatter plot to 50.
c='red': This sets the color of these specific markers to red.
label="Cluster 2": This assigns a label to this set of points, which will be used in the plot's legend if one is displayed.
"""

