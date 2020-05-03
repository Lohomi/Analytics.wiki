# Explanations and Insights to various Machine Learning Models
Hereby lies various insights as well as Visualizations of the Models

## Linear Model Visualization
### Training Data 
![Regression Line for Training Data](https://github.com/Lohomi/Analytics/blob/master/Training%20Data.png)

### Test Data
![TestData](https://github.com/Lohomi/Analytics/blob/master/Test%20Set.png)

We can see that the dataset we had in the above example had only a single independent variable, which is rarely the case when you do any   hands on project/work, let us have a look at a Linear Model that incorporates these multiple independent variables (check: MultLin.py)
  - **What is Dummy Variable Trap?**
  > The [Dummy Variable](https://www.algosome.com/articles/dummy-variable-trap-regression.html) trap is a scenario in which the independent variables are multicollinear - a scenario in which two or more        variables are highly correlated; in simple terms one variable can be predicted from the others. 
  ## What is Backward Elimination?
  When we’re building a machine learning model, it is very important that we select only those features or predictors which are necessary. Suppose we have 100 features or predictors in our dataset. That doesn’t necessarily mean that we need to have all 100 features in our model. This is because not all 100 features will have significant influence on the model. But then again, this doesn’t mean it will be true for all cases. It depends entirely on the data we have in hand. Here is more info about why we need feature selection.
There are various ways in which you can find out which features have very little impact on the model and which ones you can remove from your dataset, we’ll look at Backward Elimination and how we can do this, step by step. But before we start talking about backward elimination, make sure you make yourself familiar with P-value.

![Procedure Flow](https://miro.medium.com/max/1400/1*Jub_nEYtN0htxFpTRzRtBQ.png)

### Step 1
The first step in backward elimination is pretty simple, you just select a significance level, or select the P-value. Usually, in most cases, a 5% significance level is selected. This means the P-value will be 0.05. You can change this value depending on the project.
### Step 2
The second step is also very simple. You simply fit your machine learning model with all the features selected. So if there are 100 features, you include all of them in your model and fit the model on your test dataset. No changes here.
### Step 3
In step 3, identify the feature or predictor which has the highest P-value. Pretty simple again, right?
### Step 4
This is a significant step. Here, we take decisions. In the previous step, we identified the feature which has the highest P-value. If the P-value of this feature is greater than the significance level we selected in the first step, we remove this feature from our dataset. If the P-value of this feature, which is the highest in the set, is less than the significance level, we’ll just jump to Step 6, which means that we’re done. Remember, highest P-value greater than significance level, remove that feature.
### Step 5
Once we find out the feature which has to be removed from the dataset, we’ll do that in this step. So we remove the feature from the dataset, and we’ll fit the model again with the new dataset. After fitting the model for the new dataset, we’ll jump back to step 3.
This process continues until we reach a point in step 4 where the highest P-value from all the remaining features in the dataset is less than the significance selected in step 1. In our example, this means we iterate from step 3 to step 5 and back till the highest P-value in the dataset is less than 0.05. This could take a while. Out of the 100 assumed features, we might filter out a good 10 features this way (which is just a random number I selected). Refer the flowchart at the top of this post to get a better idea of these steps.
### Step 6
Once we reach step 6, we’re done with the feature selection process. We have successfully used backward elimination to filter out features which were not significant enough for our model.

- Let's have a look at the `code`
```python
import statsmodels.formula.api as sm
X = np.append(arr = X, values = np.ones(rows,columns),axis =1) #for a linear model we need to add a column which corresponds to the constant term b_0 in **y = b_0+b_1*x_1+ ... **
X_opt = X[rows,columns]
reg = sm.OLS(endog = y, exog = X_opt).fit()
reg.summary #Look for P-value of the independent variables
```

## Polynomial Linear Regression
First let us see how our simple linear model fits the data :

![](https://github.com/Lohomi/Analytics/blob/master/LinearReg(PolyModel).png)

We can see that the linear model does not fit the data at all, we get a R2 score of **0.50**, which is not acceptable as we want to make robust predictions, after that we fit the polynomial regression of degree 3 and hence see the visualization.

![](https://github.com/Lohomi/Analytics/blob/master/PolyRegVisualization(degree3).png)

So here we see a well fitting curve, now robust predictions can be made from this model, we can make the fitting even more accurate by increasing the Degree of the polynomia, but you will have to make sure that you are avoiding **Overfitting** of data, Overfitting leads to **high accuracy** in the **Training set** but very **poor predictions** in any new data, its often reffered to as High Variance.

| Model | R2 Score | MSE |
| ----- |:--------:|----:|
|Linear Regression Model | 0.505 | 26695878787.878784 |
|Polynomial Linear Regression | 0.980 | 1515662004.662002 |

## Decision Tree Regression Model
Decision Trees are divided into Classification and Regression Trees. Regression trees are needed when the response variable is numeric or continuous. Classification trees, as the name implies are used to separate the dataset into classes belonging to the response variable. Let's try to explains a Decision Tree Regression Model practice with Python.

![](https://miro.medium.com/max/1154/1*F9aqnTqAtKlW7qTSV1mDZA.png)

Decision Tree Regression:

![](https://miro.medium.com/max/1400/1*avwrArcpwud-MBTgf6n-qw.png)

![](https://miro.medium.com/max/1400/1*XZ220vTa7rN8ccJZZNe09w.png)

#### So how do these splits are done?
Every split in a Decision Tree Regression Model tries to reduce the **Mathematic Entropy** of the data.
**Mathematical definition of entropy**
Let us imagine we have a set of _N_ items. These items fall into two categories, _n_ have Label 1 and _m=N-n_ have Label 2. As we have seen, to get our data a bit more ordered, we want to group them by labels. We introduce the ratio

  ![](http://chart.apis.google.com/chart?cht=tx&chl=p%3D%5Cfrac%7Bn%7D%7BN%7D%2C%20%5Cqquad%7B%5Crm%20and%7D%5Cqquad%20q%3D%5Cfrac%7Bm%7D%7BN%7D%3D1-p.)

The entropy of our set is given by the following equation:

  ![](http://chart.apis.google.com/chart?cht=tx&chl=E%20%3D%20-p%20%5C%20%5Clog_2%20(p)%20-q%20%5C%20%5Clog_2%20(q).)

A set is tidy if it contains only items with the same label, and messy if it is a mix of items with different labels. Now have a look at the Entropy function, below. When there is no item with label 1 in the set (p=0) or if the set is full of items with Label 1 (p=1), the entropy is zero. If you have half with Label 1, half with Label 2 (p=1/2), the entropy is maximal (equals to 1 since it is the log base 2).

![](https://bricaud.github.io/personal-blog/images/entropy/entropyfunction2.png)

In addition to these properties, the function is symmetric with respect to p=0.5: among the two categories to classify, there not one which is messier than the other.

This function quantifies the messiness of the data.

### Let's Visualize of Decision Tree Regression Model

When we fit the model using our normal visualization code:

```python
plt.scatter(x, y, color = 'red')
plt.plot(x, y_pred, color = 'blue')
plt.title("Truth or Bluff(Decision Tree)")
plt.xlabel("Level")
plt.ylabel("Salary")
plt.show()
```
So our Model looks like this:

![Oops!](https://github.com/Lohomi/Analytics/blob/master/Decision%20Tree%20Normal%20Visualization.png)

**Whoa! Whoa!** is is a big RED FLAG for me, remember how we learned that the Decision Tree model gives a constant prediction in an interval? Well, it clearly is not the case here, The Decision Tree Regression is both non-linear and non-continuous model so the graph above seems problematic. Let us have a look at the higher resolution code for the visualization:

```python
x_grid = np.arange(min(x),max(x),0.01)
x_grid = x_grid.reshape(len(x_grid),1)
plt.scatter(x,y,color = 'red')
plt.plot(x_grid,regressor.predict(x_grid),color = 'blue')
plt.title("Truth or Bluff(Decision Tree)")
plt.xlabel("Level")
plt.ylabel("Salary")
plt.show()
```

Now we see this:

![](https://github.com/Lohomi/Analytics/blob/master/Decision%20Tree%20High%20Level%20Visualization.png)

And Yes! this is exactly what we were hoping to see, now we can make accurate predictions and our machine learning model is ready!

## Random Forest Regression 