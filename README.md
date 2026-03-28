# Customer Segmentation using K-Means Clustering

## Prodigy Infotech Machine Learning Internship — Task 02

---

## Project Overview

Customer segmentation is an important technique used by businesses to understand different types of customers.
In this project, the **K-Means Clustering algorithm** is used to group customers of a retail store based on their purchasing behavior.

The model analyzes customer data such as **Age, Annual Income, and Spending Score** and automatically groups similar customers into clusters.

These clusters help businesses design **targeted marketing strategies and personalized offers**.

---

## Dataset

Dataset used in this project:

Mall Customer Segmentation Dataset

It contains the following attributes:

* CustomerID
* Gender
* Age
* Annual Income (k$)
* Spending Score (1-100)

Dataset Source:
https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python

---

## Project Structure

```
Task-02-Customer-Segmentation
│
├── data
│   └── Mall_Customers.csv
│
├── src
│   └── kmeans_segmentation.py
│
├── outputs
│   ├── elbow_method.png
│   └── customer_clusters.png
│
└── README.md
```

---

## Methodology

The following steps were performed in this project:

1. Load and explore the dataset
2. Select relevant features (Age, Annual Income, Spending Score)
3. Use the **Elbow Method** to determine the optimal number of clusters
4. Apply the **K-Means clustering algorithm**
5. Evaluate clustering using the **Silhouette Score**
6. Visualize customer clusters
7. Interpret customer segments for business insights

---

## Elbow Method

The Elbow Method helps determine the optimal number of clusters by plotting the **Within-Cluster Sum of Squares (WCSS)** against different values of K.

The bend (elbow point) in the graph indicates the best number of clusters.

---

## Customer Segmentation Result

The algorithm grouped customers into **5 clusters** based on income and spending behavior.

Example customer groups:

* High Income High Spending
* High Income Low Spending
* Low Income High Spending
* Low Income Low Spending
* Average Customers

These insights can help businesses create targeted marketing strategies.

---

## Model Evaluation

Clustering quality was evaluated using the **Silhouette Score**, which measures how well each data point fits within its cluster.

Higher values indicate better cluster separation.

---

## Visualization

Two visualizations are generated:

1. **Elbow Method Graph**
2. **Customer Cluster Scatter Plot**
3. **3D Customer Segmentation Visualization**

These graphs are saved in the **outputs** folder.

---

## Technologies Used

* Python
* Pandas
* Matplotlib
* Seaborn
* Scikit-learn
* VS Code

---

## How to Run the Project

1. Install required libraries

```
pip install pandas matplotlib seaborn scikit-learn
```

2. Run the program

```
cd src
python kmeans_segmentation.py
```

---

## Applications

Customer segmentation is widely used in:

* Marketing strategy design
* Customer relationship management
* Personalized recommendations
* Business intelligence

---

## Author

Sejal Hanje
Machine Learning Internship Project
Prodigy Infotech
